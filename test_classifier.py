import torch
from train_classifier import DiTConfig, DiTForSequenceClassification
import torch.nn.functional as F

# 设备
device = "cuda" if torch.cuda.is_available() else "cpu"

# 和训练时一样的 tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)

# 加载配置 & 模型权重
config = DiTConfig(vocab_size=len(tokenizer), max_position_embeddings=256, num_labels=2)
model = DiTForSequenceClassification.from_pretrained(
    "saved_dit_model/epoch_3_acc_0.9219",  # 换成你的 ckpt 文件夹
    config=config
).to(device)
model.eval()

# 你自己的例子
examples = [
    "This book is absolutely amazing and well-written.",
    "The product stopped working after one week, waste of money.",
    "Describe the current state of the global supply chain.",
]

# 转成张量
inputs = tokenizer(
    examples,
    truncation=True,
    padding="max_length",
    max_length=256,
    return_tensors="pt"
).to(device)

# 推理
with torch.no_grad():
    outputs = model(input_ids=inputs["input_ids"])
    logits = outputs["logits"]
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    logits = logits.cpu().numpy()
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy() 

for text, pred, logit, prob in zip(examples, preds, logits, probs):
    label_name = "positive" if pred == 1 else "negative"
    print(f"Text: {text}")
    print(f"Predicted label: {label_name}")
    print(f"Logits: {logit}")
    print(f"Probabilities: {prob}\n")