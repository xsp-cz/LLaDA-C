# inspect_dataset.py
import random
import argparse
import pandas as pd
from datasets import load_from_disk
from transformers import AutoTokenizer

# 配置
DATASET_PATH = "amazon_polarity_processed_blockmask"
MODEL_NAME = "GSAI-ML/LLaDA-8B-Instruct"


def inspect_dataset(split="train", num_samples=20, seed=1):
    # 加载数据集
    dataset = load_from_disk(DATASET_PATH)
    if split not in dataset:
        raise ValueError(f"❌ Split '{split}' not found! 可选: {list(dataset.keys())}")

    # 固定随机种子
    random.seed(seed)
    idxs = random.sample(range(len(dataset[split])), num_samples)

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # 抽样并解码
    rows = []
    for idx in idxs:
        sample = dataset[split][idx]
        text = tokenizer.decode(sample["input_ids"], skip_special_tokens=False)
        rows.append({
            "index": idx,
            "text": text,
            "label": sample["labels"]
        })

    # 转 DataFrame 显示
    df = pd.DataFrame(rows)
    print("\n📋 随机抽样结果：")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect processed dataset samples")
    parser.add_argument("--split", type=str, default="train", help="数据集 split (train/test)")
    parser.add_argument("--num", type=int, default=5, help="抽样条数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    inspect_dataset(split=args.split, num_samples=args.num, seed=args.seed)