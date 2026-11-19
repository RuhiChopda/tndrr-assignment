# serving plan arithmetic. every number below is an assumption: change it.
# model shape: Qwen2.5-7B (28 layers, 4 KV heads, head dim 128)
layers, kv_heads, head_dim = 28, 4, 128
kv_bytes = 2          # fp16 cache
weights_gb = 4.7      # 7B at 4-bit
users, ctx = 20, 2000  # concurrent users, tokens of context each
overhead_gb = 2       # CUDA context, activations, fragmentation

per_token = 2 * layers * kv_heads * head_dim * kv_bytes  # 2 = keys + values
cache_gb = per_token * users * ctx / 1e9
total = weights_gb + cache_gb + overhead_gb

print(f"KV cache per token: {per_token / 1024:.0f} KB")
print(f"KV cache for {users} users x {ctx} tokens: {cache_gb:.2f} GB")
print(f"total: {total:.1f} GB of 24 GB")
