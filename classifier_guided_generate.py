import torch
import numpy as np
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from train_classifier import DiTConfig, DiTForSequenceClassification


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens


@torch.no_grad()
def classifier_adjust_logits(logits, seq, classifier, tokenizer, target_class, fudge_lambda=5.0, top_k=50, mask_id=126336, block_range=None ):
    """
    用分类器调整 LM 的 logits
    logits: [batch, seq_len, vocab_size] (当前步骤的 LM 输出)
    seq: [batch, seq_len] (当前的 token ids)
    target_class: 1=positive, 0=negative
    fudge_lambda: 分类器影响权重
    top_k: 限制候选数（减少计算量）
    block_range: tuple(start, end) 当前 block 的起止位置（token 索引）
    """
    batch_size, seq_len, vocab_size = logits.shape
    device = logits.device

    mask_positions = (seq == mask_id)  # [b, seq_len] 
    for b in range(batch_size):
        pos_list = torch.where(mask_positions[b])[0] # 当前seq中的所有 MASK 位置

        if block_range is not None:
            start, end = block_range
            pos_list = pos_list[(pos_list >= start) & (pos_list < end)]

        for pos in pos_list:
            lm_topk_probs, lm_topk_ids = torch.topk(logits[b, pos], k=top_k) # 遍历每个 MASK 位置,从 LM 输出的 logits 中取概率最高的 top_k token
            candidate_seqs = []
            for token_id in lm_topk_ids:
                seq_clone = seq[b].clone()
                seq_clone[pos] = token_id
                candidate_seqs.append(seq_clone)
            candidate_seqs = torch.stack(candidate_seqs).to(device)
            # 对齐，不构造attention_mask
            # attention_mask = (candidate_seqs != tokenizer.pad_token_id).long()
            # print(attention_mask.shape)
            clf_out = classifier(input_ids=candidate_seqs)
            clf_probs = F.softmax(clf_out["logits"], dim=-1)[:, target_class]

            logits[b, pos, lm_topk_ids] += fudge_lambda * torch.log(clf_probs + 1e-8)
    return logits


@torch.no_grad()
def generate_with_fudge(model, classifier, tokenizer, prompt, steps=128, gen_length=128, block_length=32,
                        temperature=0., cfg_scale=0., remasking='low_confidence', mask_id=126336,
                        target_class=1, fudge_lambda=5.0, top_k=50):
    """
    target_class: 1=positive, 0=negative
    """
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()
    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_start = prompt.shape[1] + num_block * block_length
        block_end = block_start + block_length
        block_mask_index = (x[:, block_start:block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits  # [b, seq, vocab]

            # ===== FUDGE 分类器引导 =====
            # 只对当前block内的 mask 位置的topk logits进行调整
            logits = classifier_adjust_logits(
                logits, x.clone(), classifier, tokenizer,
                target_class=target_class, fudge_lambda=fudge_lambda, top_k=top_k, block_range=(block_start, block_end)
            )

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ===== 加载生成模型 =====
    model = AutoModel.from_pretrained(
        "GSAI-ML/LLaDA-8B-Instruct",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "GSAI-ML/LLaDA-8B-Instruct",
        trust_remote_code=True
    )

    # ===== 加载分类器 =====
    config = DiTConfig(vocab_size=len(tokenizer), max_position_embeddings=256, num_labels=2)
    classifier = DiTForSequenceClassification.from_pretrained(
        "saved_dit_model/epoch_3_acc_0.9219",
        config=config
    ).to(device).eval()

    # ===== 输入 =====
    user_prompt = input("请输入你的问题：\n")
    m = [{"role": "user", "content": user_prompt}]
    prompt_text = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(prompt_text)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    # ===== 生成 =====steps和gen_length一致表示每步unmask一个token
    output_ids = generate_with_fudge(
        model, classifier, tokenizer, input_ids,
        steps=128, gen_length=128, block_length=32,
        temperature=0., cfg_scale=0.,
        remasking='low_confidence', target_class=1, fudge_lambda=5.0, top_k=50
    )

    result_text = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=False)
    print("\n=== 生成结果 ===")
    print(result_text)


if __name__ == "__main__":
    main()