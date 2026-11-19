# rough GPU memory to fine-tune a 7B model, activations not included
P = 7e9
lora_p = 40e6  # r=16 on all linear layers of a Llama-style 7B

# bytes per parameter
# full: fp16 weights 2 + fp16 grads 2 + Adam m,v in fp32 8 + fp32 master 4
full = P * (2 + 2 + 8 + 4)
# lora: frozen fp16 base, only the small adapter gets grads + Adam (fp32)
lora = P * 2 + lora_p * (4 + 4 + 8)
# qlora: same adapter, but the frozen base is stored in 4 bits
qlora = P * 0.5 + lora_p * (4 + 4 + 8)

for name, b in [("full", full), ("lora", lora), ("qlora", qlora)]:
    print(f"{name:6}{b / 1e9:7.1f} GB  (+ activations)")
