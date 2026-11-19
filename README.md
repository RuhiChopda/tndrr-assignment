# tndrr AI/ML internship assignment

Easiest path: open `run_all.ipynb` in Colab (T4 GPU) and run all cells.

Three small tasks, one folder each. Install once with
`pip install -r requirements.txt`.

## Task 1: LoRA fine-tune (`task1_lora/`)
Turns plain-English requests ("remind me to call mom tomorrow at 5pm") into
a fixed JSON format with Qwen2.5-0.5B-Instruct. Run on a free Colab GPU:

    python make_data.py   # 450 train / 100 test (30 use unseen phrasings)
    python train.py       # saves the adapter to out/lora
    python eval.py        # base vs fine-tuned, writes misses.json
    python mem_calc.py    # 7B memory: full vs LoRA vs QLoRA

## Task 2: RAG from scratch (`task2_rag/`)
Embeddings (bge-small) + FAISS, no frameworks. Put a public PDF (30+ pages)
in the folder, then write 15 questions in `questions.json`. Each `passage`
must be copied exactly from the document, under 40 words.

    python rag.py doc.pdf eval            # recall@5 at 100 and 300 words
    python rag.py doc.pdf ask "question"  # answers via a local Ollama model

## Task 3: local model (`task3_local/`)
Needs Ollama running. Pass any two model tags to compare:

    ollama pull qwen2.5:1.5b-instruct-fp16
    ollama pull qwen2.5:1.5b-instruct-q4_K_M
    python bench.py qwen2.5:1.5b-instruct-fp16 qwen2.5:1.5b-instruct-q4_K_M
    python kv_calc.py   # edit the assumptions at the top first

## Report
After the runs, `python report.py` (from the repo root) builds `report.pdf`
(under 4 pages). It pulls every number from the run outputs and marks gaps
`[RUN NEEDED]`. `STUDY.md` has the explanations to learn from.

## Still yours to do
- Run everything and use your own numbers; nothing is pre-filled.
- Pick the document and write the 15 questions.
- Failure cases, the "why" for LoRA settings, BM25/re-ranker, KV cache and
  quantisation explanations: write them in your own words.
- 4-page PDF report, then submit before Thursday 19 Nov, 11:59 PM IST.
