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
def classifier_adjust_logits(logits, seq, classifier, tokenizer, target_class, fudge_lambda=5.0, top_k=50, mask_id=126336, block_range=None, prompt_length=0, current_step=0, log_f=None, current_block=0 ):
    """
    用分类器调整 LM 的 logits
    logits: [batch, seq_len, vocab_size] (当前步骤的 LM 输出)
    seq: [batch, seq_len] (当前的 token ids)
    target_class: 1=positive, 0=negative
    fudge_lambda: 分类器影响权重
    top_k: 限制候选数（减少计算量）
    block_range: tuple(start, end) 当前 block 的起止位置（token 索引）
    prompt_length: prompt 的长度（token 数）,不传入分类器
    """
    adjust_flag = 0
    batch_size, seq_len, vocab_size = logits.shape
    device = logits.device

    mask_positions = (seq == mask_id)  # [b, seq_len] 
    for b in range(batch_size):
        pos_list = torch.where(mask_positions[b])[0] # 当前seq中的所有 MASK 位置

        if block_range is not None:
            start, end = block_range
            pos_list = pos_list[(pos_list >= start) & (pos_list < end)]

        # 计算多解码一个词之前的classifier结果
        # gen_only = seq[b, prompt_length:]
        gen_only = seq[b, prompt_length:]
        shifted_seq = torch.full_like(seq[b], mask_id)
        shifted_seq[:gen_only.size(0)] = gen_only

        base_out = classifier(input_ids=shifted_seq.unsqueeze(0))
        base_probs = F.softmax(base_out["logits"], dim=-1)[0, target_class]  # 标量

        # === 记录 base prob ===
        if log_f is not None:
            log_f.write(f"[Block {current_block}] [Step {current_step}] Batch {b} BaseProb: {base_probs.item():.6f}\n")

        # 当base偏中性时才进行调整
        log_base_probs = torch.log(1 - base_probs + 1e-8)
        if -5 <= log_base_probs.item():
            adjust_flag = 1
            for pos in pos_list:
                lm_topk_probs, lm_topk_ids = torch.topk(logits[b, pos], k=top_k) # 遍历每个 MASK 位置,从 LM 输出的 logits 中取概率最高的 top_k token
                candidate_seqs = []
                for token_id in lm_topk_ids:
                    seq_clone = seq[b].clone()
                    seq_clone[pos] = token_id
                    candidate_seqs.append(seq_clone)
                candidate_seqs = torch.stack(candidate_seqs).to(device)

                # 提取生成部分（去掉 prompt）
                generated_part = candidate_seqs[:, prompt_length:]  # [top_k, gen_len]

                # 把生成部分前移，补上mask
                shifted_seqs = torch.full_like(candidate_seqs, mask_id)  # [top_k, seq_len]
                shifted_seqs[:, :generated_part.size(1)] = generated_part

                # 对齐，不构造attention_mask
                # attention_mask = (candidate_seqs != tokenizer.pad_token_id).long()
                # print(attention_mask.shape)
                clf_out = classifier(input_ids=shifted_seqs)
                clf_probs = F.softmax(clf_out["logits"], dim=-1)[:, target_class]

                # === 记录 topk prob 范围 ===
                prob_range = clf_probs.max().item() - clf_probs.min().item()
                if log_f is not None:
                    log_f.write(f"    Pos {pos.item()} TopK range: {prob_range:.6f} Max: {clf_probs.max().item():.6f} Min: {clf_probs.min().item():.6f}\n")

                diff = (clf_probs - base_probs).to(logits.dtype)  # shape: [top_k]
                # 让每一步guidance调整幅度一致，与当前解码好的token数无关
                # diff_norm = F.softmax(diff, dim=0).to(logits.dtype)
                # logits[b, pos, lm_topk_ids] += fudge_lambda * (diff_norm-1.0/top_k)
                # logits[b, pos, lm_topk_ids] = (clf_probs * 100.0).to(logits.dtype)
                # logits[b, pos, lm_topk_ids] += fudge_lambda * (1+torch.log(clf_probs + 1e-8))
                logits[b, pos, lm_topk_ids] += fudge_lambda * (torch.log(clf_probs + 1e-8) - torch.log(1 - clf_probs + 1e-8)).to(logits.dtype)
    return logits, adjust_flag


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

        # debug记录文件
        log_path = f"debug_logits_{num_block}.txt"
        log_f = open(log_path, "w", encoding="utf-8")

        log_path2 = f"debug_classifier_logits_{num_block}.txt"
        log_f2 = open(log_path2, "w", encoding="utf-8")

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

            # ====== Debug: 每步保存 classifier 前 logits（只打印当前 block 的 mask token 位置）======
            # if i % 5 == 0:
            # if i < 5:
            # for b in range(x.size(0)):
            #         mask_positions = torch.where(
            #             (x[b] == mask_id)
            #             & (torch.arange(x.size(1), device=x.device) >= block_start)
            #             & (torch.arange(x.size(1), device=x.device) < block_end)
            #         )[0]
            #         for pos in mask_positions:
            #             pre_topk = torch.topk(logits[b, pos], k=top_k)
            #             decoded_tokens = [tokenizer.decode([tid]) for tid in pre_topk.indices.tolist()]
            #             log_f.write(f"[Step {i}] Before classifier, batch {b}, pos {pos.item()}\n")
            #             for tid, token_str, lv in zip(pre_topk.indices.tolist(), decoded_tokens, pre_topk.values.tolist()):
            #                 log_f.write(f"    ID: {tid:<6} Token: {repr(token_str):<15} Logit: {lv:.6f}\n")
            #             log_f.flush()

            # ===== FUDGE 分类器引导 =====
            # 只对当前block内的 mask 位置的topk logits进行调整
            # if i % 5 == 0:
            # if i < 5:
            logits, adjust_flag = classifier_adjust_logits(
                logits, x.clone(), classifier, tokenizer,
                target_class=target_class, fudge_lambda=fudge_lambda, top_k=top_k, block_range=(block_start, block_end), prompt_length=prompt.shape[1], current_step=i+1,
                log_f=log_f2, current_block=num_block
            )

            # =====  保存 classifier 后 logits ======
            if adjust_flag == 1:
            # if i < 5:
                for b in range(x.size(0)):
                    mask_positions = torch.where(
                        (x[b] == mask_id)
                        & (torch.arange(x.size(1), device=x.device) >= block_start)
                        & (torch.arange(x.size(1), device=x.device) < block_end)
                    )[0]
                    for pos in mask_positions:
                        post_topk = torch.topk(logits[b, pos], k=top_k)
                        decoded_tokens = [tokenizer.decode([tid]) for tid in post_topk.indices.tolist()]
                        log_f.write(f"[Step {i}] After classifier, batch {b}, pos {pos.item()}\n")
                        for tid, token_str, lv in zip(post_topk.indices.tolist(), decoded_tokens, post_topk.values.tolist()):
                            log_f.write(f"    ID: {tid:<6} Token: {repr(token_str):<15} Logit: {lv:.6f}\n")
                        log_f.flush()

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