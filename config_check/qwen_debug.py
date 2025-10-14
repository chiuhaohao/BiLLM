from transformers import Qwen2ForCausalLM
import torch

print("="*60)
print("Testing position_embeddings computation")
print("="*60)

qwen_model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype="auto")
qwen_model.eval()

batch_size = 1
seq_len = 10
hidden_size = qwen_model.config.hidden_size
device = "cpu"
dtype = next(iter(qwen_model.parameters())).dtype

hidden_states = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
layer = qwen_model.model.layers[0]

# Get rotary embedding
rotary_emb = qwen_model.model.rotary_emb
print(f"\nRotary embedding: {type(rotary_emb)}")
print(f"Rotary embedding device: {rotary_emb.inv_freq.device}")

# Compute position_embeddings manually
position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
print(f"\nPosition IDs shape: {position_ids.shape}")

# Call rotary_emb forward to get position embeddings
print("\n--- Attempt: Compute position_embeddings using rotary_emb ---")
try:
    # The rotary_emb forward takes position_ids and computes cos, sin
    position_embeddings = rotary_emb(hidden_states, position_ids)
    print(f"Success! position_embeddings type: {type(position_embeddings)}")
    if isinstance(position_embeddings, tuple):
        print(f"  cos shape: {position_embeddings[0].shape}")
        print(f"  sin shape: {position_embeddings[1].shape}")
    else:
        print(f"  position_embeddings shape: {position_embeddings.shape}")
except Exception as e:
    print(f"Failed: {type(e).__name__}: {e}")

print("\n--- Attempt: Pass position_embeddings to layer ---")
try:
    position_embeddings = rotary_emb(hidden_states, position_ids)
    with torch.no_grad():
        output = layer(
            hidden_states, 
            position_ids=position_ids,
            position_embeddings=position_embeddings
        )
    print(f"Success! Output shape: {output[0].shape}")
except Exception as e:
    print(f"Failed: {type(e).__name__}: {e}")

print("\n--- Attempt: With past_key_values ---")
try:
    from transformers.cache_utils import DynamicCache
    position_embeddings = rotary_emb(hidden_states, position_ids)
    cache = DynamicCache()
    with torch.no_grad():
        output = layer(
            hidden_states, 
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=cache
        )
    print(f"Success! Output shape: {output[0].shape}")
except Exception as e:
    print(f"Failed: {type(e).__name__}: {e}")