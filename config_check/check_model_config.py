from transformers import AutoConfig

models = [
    "facebook/opt-6.7b",
    "meta-llama/Llama-2-7b-hf",
    "Qwen/Qwen2.5-0.5B",
]

for model_name in models:
    print(f"\n{'='*50}")
    print(f"Model: {model_name}")
    print(f"{'='*50}")

    # Load model configuration
    config = AutoConfig.from_pretrained(model_name)

    # Print full config
    print(config)

    # Print key fields for layer access
    key_fields = [
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
        "model_type",
        "architectures",
    ]
    
    print("\n--- Key Fields ---")
    for key in key_fields:
        if hasattr(config, key):
            print(f"{key}: {getattr(config, key)}")

    # Print embedding-related fields
    print("\n--- Embedding Config ---")
    embedding_fields = [
        "intermediate_size",
        "rope_theta",
        "use_cache",
        "attention_dropout",
        "hidden_dropout_prob",
        "layer_norm_eps",
    ]
    for key in embedding_fields:
        if hasattr(config, key):
            print(f"{key}: {getattr(config, key)}")

    print(f"{'='*50}")