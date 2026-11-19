# Study notes (read these, then say them in your own words)

## Task 1: why these LoRA settings
- **Rank 16, alpha 32.** Rank is how many numbers describe each weight
  update. Our task is narrow (3 JSON shapes), so a small rank is enough; 8
  would likely work too, 64 would just add parameters. Alpha/rank = 2 is the
  usual scaling, it sets how loudly the adapter speaks versus the base.
- **Target modules q,k,v,o.** Attention layers only. Cheap, and enough to
  change output style. Adding gate/up/down (the MLP) helps if the task needs
  new knowledge; ours only needs a format.
- **LR 2e-4.** LoRA adapters start at zero and are small, so they tolerate a
  much higher rate than full fine-tuning (about 1e-5).
- **2 epochs.** 450 examples of repetitive templates: the loss flattens
  fast, more epochs mostly memorise phrasings.
- **Loss only on the answer.** The prompt tokens are masked (-100), so the
  model learns to produce JSON, not to repeat the question.
- **Why failures happen.** 30 test items use phrasings never seen in
  training ("ping me to...", "catch up with..."). The model learned surface
  templates, so it can pick the wrong intent or copy the wrong span. Look at
  your own `misses.json` and say which of these it was.

## Task 1(d): memory for a 7B model (7e9 parameters)
Per parameter, mixed-precision Adam:

| part | bytes |
|---|---|
| fp16 weights | 2 |
| fp16 gradients | 2 |
| Adam momentum + variance (fp32) | 8 |
| fp32 master weights | 4 |
| total | 16 |

- **(a) Full:** 7e9 x 16 = **112 GB**, plus activations.
- **(b) LoRA:** base frozen in fp16 = 14 GB. Adapter (r=16, all linear
  layers) is about 40M params x 16 bytes = 0.6 GB. Total **about 14.6 GB**.
- **(c) QLoRA:** base in 4-bit = 7e9 x 0.5 = 3.5 GB, plus the same 0.6 GB
  adapter. Total **about 4.1 GB**. Add 1-3 GB for activations, so a 16 GB
  GPU is comfortable.

## Task 2
- **BM25** is keyword scoring: it rewards rare words that appear in both the
  question and a chunk (IDF) and saturates repeated words (term frequency).
  Embeddings capture meaning but blur exact things: names, IDs, error codes,
  numbers. BM25 catches those. Combining both (hybrid search, e.g. merging
  the two ranked lists) beats either alone.
- **Re-ranker** (cross-encoder): the embedding search returns, say, 20
  candidates cheaply. The re-ranker reads the question and each candidate
  *together* in one model pass and scores the pair. That is more accurate
  but too slow to run over the whole corpus, so it only reorders the top
  candidates.
- **Chunk size:** small chunks are precise but may split an answer across
  two chunks; large chunks keep context but dilute the embedding with other
  topics. Say which won in *your* numbers and give this as the reason.
- **Typical failures to look for in your misses:** the answer is split
  across a chunk boundary; the question uses different words than the text
  (paraphrase); a table or list was flattened by PDF extraction.

## Task 3
- **KV cache.** While generating, each new token must attend to all earlier
  tokens, which needs their key and value vectors in every layer. Recomputing
  them each step would be wasteful, so they are stored: the KV cache. It
  grows with every token and every user:
  bytes per token = 2 (K and V) x layers x kv_heads x head_dim x bytes.
  Faster generation, but memory.
- **Why quantisation saves memory.** Weights are stored with fewer bits,
  e.g. 4 instead of 16, so a 7B model drops from about 14 GB to about 4 GB.
  Decoding is memory-bandwidth bound, so moving fewer bytes also usually
  makes it faster. Cost: small rounding errors, so quality can dip.
- **Serving 20 users on a 24 GB GPU** (see `kv_calc.py`): 7B model at 4-bit
  is about 4.7 GB. Qwen2.5-7B uses 56 KB of KV cache per token (28 layers,
  4 KV heads, head dim 128, fp16). Assume 2,000 tokens per user:
  20 x 2000 x 56 KB = 2.3 GB. Add about 2 GB overhead: **about 9 GB**, so it
  fits with room to spare. Use vLLM (continuous batching, paged KV cache)
  instead of one request at a time. At 16-bit weights (15 GB) it still fits
  at roughly 19 GB. The real limit is throughput: 20 users share the GPU, so
  per-user tokens/sec drops. Measure it, then set a cap on concurrent
  requests and queue the rest.
