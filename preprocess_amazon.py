# prepare_dataset.py
import os
import random
from datasets import load_from_disk
from transformers import AutoTokenizer
from datasets import DatasetDict

# 本脚本用于预处理 Amazon Polarity 数据集
# 包括两种预处理方式：
# 1. 普通预处理：将文本 tokenized，并将 padding token 替换为 [MASK] token
# 2. Block Mask 预处理：在普通预处理基础上，先等概率随机决定当前生成到的块位置，再把这一块等概率随机 mask 一部分 token
# 存储到两个文件夹下
# main函数开头的tokenizer 需要根据模型修改！！！！！！！！
MASK_ID = 126336
MAX_LEN = 256
OUTPUT_DIR = "amazon_polarity_processed_base"
OUTPUT_DIR_WITH_MASK = "amazon_polarity_processed_blockmask_base"


def preprocess_function(examples, tokenizer):
    tokenized = tokenizer(
        examples["content"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )
    tokenized["labels"] = examples["label"]

    pad_token_id = tokenizer.pad_token_id
    # 替换 PAD 为 [MASK]
    for i, ids in enumerate(tokenized["input_ids"]):
        tokenized["input_ids"][i] = [
            MASK_ID if tid == pad_token_id else tid
            for tid in ids
        ]
    # attention_mask 全设为 1（和 inference 方式保持一致）
    tokenized["attention_mask"] = [[1] * len(ids) for ids in tokenized["input_ids"]]

    return tokenized

def block_masking(input_ids, mask_id, block_size=32):
    """
    按 block_size 划分 input_ids
    随机选择保留的块数，mask 住后面的块
    最后一个保留块内再随机 mask 一部分 token
    """
    random_mask_ratio = random.uniform(0, 1) 
    num_tokens = len(input_ids)
    num_blocks = (num_tokens + block_size - 1) // block_size

    if num_blocks <= 1:
        # 长度不足一个 block → 直接随机 mask 一部分 token
        return [
            mask_id if random.random() < random_mask_ratio else tid
            for tid in input_ids
        ]

    # 随机保留块数（最少留 1 块，最多留 num_blocks - 1 块）
    keep_blocks = random.randint(1, num_blocks - 1)

    mask_start_pos = keep_blocks * block_size

    masked_ids = []
    for idx, tid in enumerate(input_ids):
        if idx >= mask_start_pos:
            masked_ids.append(mask_id)  # 后面 block 全部 mask
        else:
            masked_ids.append(tid)

    # 在最后一个保留的 block 内随机 mask
    last_block_start = (keep_blocks - 1) * block_size
    last_block_end = min(last_block_start + block_size, num_tokens)
    for idx in range(last_block_start, last_block_end):
        if masked_ids[idx] != mask_id and random.random() < random_mask_ratio:
            masked_ids[idx] = mask_id

    return masked_ids

def preprocess_with_blockmask(examples, tokenizer):
    """先执行普通版预处理, 再做 block mask"""
    processed = preprocess_function(examples, tokenizer)
    for i, ids in enumerate(processed["input_ids"]):
        processed["input_ids"][i] = block_masking(ids, MASK_ID)
    return processed

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(
            "./../LLaDA-8B-Base",
            trust_remote_code=True
        )
    
    if os.path.exists(OUTPUT_DIR):
        print(f"已存在 {OUTPUT_DIR}，跳过处理。")
    else:

        dataset = load_from_disk("amazon_polarity")
        dataset = dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True)

        # 保留训练需要的列
        keep_cols = ["input_ids", "attention_mask", "labels"]
        dataset = {
            split: dataset[split].remove_columns(
                [c for c in dataset[split].column_names if c not in keep_cols]
            )
            for split in dataset
        }

        dataset = DatasetDict(dataset)  # 保证是 DatasetDict 格式
        dataset.save_to_disk(OUTPUT_DIR)
        print(f"amazon数据集已处理并保存到 {OUTPUT_DIR}")
    
    # Block Mask 版本
    if not os.path.exists(OUTPUT_DIR_WITH_MASK):
        dataset = load_from_disk("amazon_polarity")
        dataset_block = dataset.map(lambda x: preprocess_with_blockmask(x, tokenizer), batched=True)
        keep_cols = ["input_ids", "attention_mask", "labels"]
        dataset_block = {
            split: dataset_block[split].remove_columns(
                [c for c in dataset_block[split].column_names if c not in keep_cols]
            )
            for split in dataset_block
        }
        dataset_block = DatasetDict(dataset_block)
        dataset_block.save_to_disk(OUTPUT_DIR_WITH_MASK)
        print(f"已保存Block Mask版到 {OUTPUT_DIR_WITH_MASK}")
    else:
        print(f"{OUTPUT_DIR_WITH_MASK} 已存在，跳过生成。")

        