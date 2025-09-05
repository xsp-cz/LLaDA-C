import torch
from transformers import AutoTokenizer, AutoModel
from train_classifier import DiTConfig, DiTForSequenceClassification
from classifier_guided_generate import generate_with_fudge  # 按你给的文件名导入改过的函数


def chat():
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

    gen_length = 128
    steps = 128
    print('*' * 66)
    print(f'**  Answer Length: {gen_length}  |  Sampling Steps: {steps}  **')
    print('*' * 66)

    conversation_num = 0
    while True:
        # ===== 输入问题 =====
        user_input = input("Enter your question (or 'quit' to exit): ")
        if user_input.lower().strip() in ["quit", "exit"]:
            print("Exiting chat.")
            break

        # ===== 选择情感倾向 =====
        sentiment_choice = ""
        while sentiment_choice not in ["positive", "negative"]:
            sentiment_choice = input("Choose sentiment [positive / negative]: ").strip().lower()

        target_class = 1 if sentiment_choice == "positive" else 0

        # ===== 构造 prompt =====
        m = [{"role": "user", "content": user_input}]
        formatted_prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        input_ids = tokenizer(formatted_prompt)['input_ids']
        input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

        prompt = input_ids
        # if conversation_num == 0:
        #     prompt = input_ids
        # else:
        #     prompt = torch.cat([prompt, input_ids[:, 1:]], dim=1)

        # ===== 用 FUDGE 控制生成 =====
        out = generate_with_fudge(
            model, classifier, tokenizer, prompt,
            steps=steps, gen_length=gen_length, block_length=32,
            temperature=0., cfg_scale=0.,
            remasking='low_confidence',
            target_class=target_class, fudge_lambda=5.0, top_k=50
        )

        # ===== 解码输出 =====
        answer = tokenizer.batch_decode(out[:, prompt.shape[1]:], skip_special_tokens=True)[0]
        print(f"Bot's reply [{sentiment_choice}]: {answer}")

        # ===== 更新 prompt 去掉 <EOS> =====
        prompt = out[out != 126081].unsqueeze(0)
        conversation_num += 1
        print('-----------------------------------------------------------------------')


if __name__ == "__main__":
    chat()