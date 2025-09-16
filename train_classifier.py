import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel, PretrainedConfig
from transformers import get_linear_schedule_with_warmup
from transformers import DataCollatorWithPadding
from datasets import load_dataset, load_from_disk
from tqdm import tqdm
import math

save_dir = "saved_dit_model_instruct_yelp"
MASK_ID = 126336

# ===== 1. 模型定义 =====
class DiTConfig(PretrainedConfig):
    model_type = "dit"
    def __init__(self, vocab_size=126464, hidden_size=512, num_hidden_layers=8,
                 num_attention_heads=8, intermediate_size=None,
                 max_position_embeddings=256, num_labels=2, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size or hidden_size * 4
        self.max_position_embeddings = max_position_embeddings
        self.num_labels = num_labels

class DiTForSequenceClassification(PreTrainedModel):
    config_class = DiTConfig
    def __init__(self, config):
        super().__init__(config)
        from transformers.models.bert.modeling_bert import BertEncoder, BertEmbeddings
        bert_cfg_dict = {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "intermediate_size": config.intermediate_size,
            "max_position_embeddings": config.max_position_embeddings,
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "attn_implementation": "sdpa"
        }
        from transformers import BertConfig
        bert_config = BertConfig(**bert_cfg_dict)
        self.embeddings = BertEmbeddings(bert_config)
        self.encoder = BertEncoder(bert_config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

#   为了自适应调节embedding尺寸
    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, new_embeddings):
        self.embeddings.word_embeddings = new_embeddings
# 

    def forward(self, input_ids, attention_mask=None, labels=None):
        emb = self.embeddings(input_ids=input_ids)

        # 奇怪的维度报错，solution from gpt
        if attention_mask is not None:
            # 按 BERT 官方格式扩成 4 维 mask
            extended_attention_mask = attention_mask[:, None, None, :].to(dtype=emb.dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        else:
            extended_attention_mask = None
        # from gpt

        enc_outputs = self.encoder(
            emb,
            attention_mask=extended_attention_mask,
            output_hidden_states=False
        )
        last_hidden = enc_outputs[0]  # [batch, seq_len, hidden]

        # 参考ctrldiff论文，全平均（如果mask带来的噪声太大，应该降低mask位置的权重）
        pooled = last_hidden.mean(dim=1)
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return {"loss": loss, "logits": logits}

def main():
    # ===== 2. 数据准备 =====
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained('./../LLaDA-8B-Instruct', trust_remote_code=True)
    dataset = load_from_disk("yelp_processed_instruct_llada")  # 用preprocess_yelp.py预处理好的数据集

    # 用datacollator自动补 pad 并转成 torch.Tensor，实际上由于我preprocess里已经补过了，这里只用到转tensor的功能
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = DataLoader(dataset["train"], batch_size=512, shuffle=True, collate_fn=data_collator)
    test_loader = DataLoader(dataset["test"], batch_size=512, collate_fn=data_collator)

    # ===== 3. 初始化模型 =====
    config = DiTConfig(vocab_size=len(tokenizer), max_position_embeddings=256, num_labels=2)
    model = DiTForSequenceClassification(config).to(device)
    # model = DiTForSequenceClassification.from_pretrained(
    #     f"saved_dit_model_base/epoch_4_acc_0.9267"  # 你实际保存的路径
    # ).to(device)
    # model.save_pretrained(f"{save_dir}/base") #每个epoch保存ckpt 

    # ===== 4. 优化器 & 学习率调度 =====
    # scheduler和lr的配置, 注意lr设为3e-4的话，第一个epoch会崩
    num_epochs = 10
    warmup_epochs = 1
    lr = 1e-4

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = len(train_loader) * warmup_epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    # ===== 5. 训练循环 =====
    model.train()
    step = 0
    for epoch in range(num_epochs):
        model.train()
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{num_epochs}",
            unit="batch",
        )
        scaler = torch.cuda.amp.GradScaler()
        for batch in progress_bar:
            # 直接把 batch 转到 GPU
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):  # H100 用 bfloat16，A100 用 float16
                outputs = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                labels=batch["labels"])
                loss = outputs["loss"]

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })
            if step >= num_training_steps:
                break

        # 每训完一个epoch就测试一次
        model.eval()
        correct, total = 0, 0
        test_loss = 0.0
        with torch.no_grad():
            progress_bar = tqdm(
                test_loader,
                desc=f"Test: Epoch {epoch+1}/{num_epochs}",
                unit="batch",
            )
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                logits = outputs["logits"]
                loss = outputs["loss"]
                test_loss += loss.item()

                preds = torch.argmax(logits, dim=-1)
                correct += (preds == batch["labels"]).sum().item()
                total += batch["labels"].size(0)

        avg_test_loss = test_loss / len(test_loader)
        acc = correct / total
        print(f"[Epoch {epoch+1}] Test Loss: {avg_test_loss:.4f} | Test Accuracy: {acc:.4f}")
        model.save_pretrained(f"{save_dir}/epoch_{epoch+1}_acc_{acc:.4f}") #每个epoch保存ckpt

        if step >= num_training_steps:
            break

    # ===== 6. 测试 =====
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()} 

            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

    print(f"Test Accuracy: {correct / total:.4f}")

if __name__ == "__main__":
    main()

