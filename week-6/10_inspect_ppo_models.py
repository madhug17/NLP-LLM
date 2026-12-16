from transformers import AutoConfig, AutoTokenizer
models = {
    "SFT Actor": "./sft_model",
    "Reward Model": "./reward_model"
}

for name, path in models.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    config = AutoConfig.from_pretrained(path)

    print("Architecture:", config.architectures)
    print("Model type:", config.model_type)
    print("Vocabulary size:", config.vocab_size)
    print("Hidden size:", getattr(config, "hidden_size", "Not available"))

    tokenizer = AutoTokenizer.from_pretrained(path)
    print("Tokenizer vocabulary:", len(tokenizer))
    print("EOS token:", tokenizer.eos_token)
    print("PAD token:", tokenizer.pad_token)
