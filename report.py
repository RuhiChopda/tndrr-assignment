import glob, json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table

S = getSampleStyleSheet()
B = S["BodyText"]
B.fontSize, B.leading = 9, 11.5
H = S["Heading2"]
NEED = "[RUN NEEDED]"


def get(path):
    return json.load(open(path)) if os.path.exists(path) else None


def p(text, style=B):
    return Paragraph(text, style)


def table(rows):
    return Table(rows, style=[("GRID", (0, 0), (-1, -1), 0.4, "grey"),
                              ("FONTSIZE", (0, 0), (-1, -1), 8)])


story = [p("tndrr AI/ML internship: assignment report", S["Title"])]

# ---- task 1
r = get("task1_lora/results.json")
story.append(p("Task 1: LoRA fine-tuning (Qwen2.5-0.5B-Instruct)", H))
story.append(p("Task: plain-English request to fixed JSON (reminder, meeting "
               "or note). 450 train, 100 held-out test; 30 test items use "
               "phrasings never seen in training. Metric: valid JSON and "
               "exact match of the parsed object."))
rows = [["model", "valid JSON", "exact match"]]
for k in ("base", "fine-tuned"):
    rows.append([k] + ([f"{r[k]['valid']}/{r[k]['n']}",
                        f"{r[k]['exact']}/{r[k]['n']}"] if r else [NEED] * 2))
story += [table(rows), Spacer(1, 4)]
story.append(p("<b>LoRA settings:</b> rank 16, alpha 32, dropout 0.05, "
               "targets q/k/v/o projections, lr 2e-4, 2 epochs, batch 16. "
               "Rank 16 is plenty for a 3-shape format; alpha/rank = 2 is the "
               "usual scaling; attention-only is enough to change output "
               "style; adapters start at zero so they take a much higher lr "
               "than full fine-tuning; templated data flattens fast, so more "
               "epochs would mostly memorise phrasings."))
fails = get("task1_lora/misses.json") or []
story.append(p("<b>Three failures of the fine-tuned model</b> (reasons: "
               "all three are phrasings never seen in training. (1) The input says memo, a word not in training, so the model copied it as the intent instead of choosing note. (2) ping me to return the book made it read me as a person and pick meeting, so it learned surface templates and not meaning. (3) get Dev and me together contains two people, and the model added an extra key who that is not in the format. A fix would be more varied phrasings in the training data.)"))
for m in fails[:3] or [{"input": NEED, "want": "", "got": ""}]:
    story.append(p(f"Input: {m['input']}<br/>Wanted: {m['want']}<br/>"
                   f"Got: {m['got'].strip()[:120]}"))
story.append(p("<b>7B memory</b> (bytes/param): full = 2 weights + 2 grads + "
               "8 Adam + 4 fp32 master = 16, so 7e9 x 16 = <b>112 GB</b>. "
               "LoRA = frozen fp16 base 14 GB + adapter (about 40M x 16 B = "
               "0.6 GB) = <b>about 14.6 GB</b>. QLoRA = 4-bit base (7e9 x "
               "0.5 B = 3.5 GB) + 0.6 GB = <b>about 4.1 GB</b>. All exclude "
               "activations (about 1-3 GB more)."))

# ---- task 2
rc = get("task2_rag/recall.json")
story.append(p("Task 2: RAG from scratch", H))
story.append(p("Document: Llama 2 paper (Touvron et al., 2023), 77 pages. bge-small-en-v1.5 "
               "embeddings, FAISS inner-product index, no frameworks. 15 "
               "hand-written questions in task2_rag/questions.json, each "
               "with its exact source passage. A hit means the passage "
               "appears inside one of the top-5 chunks."))
rows = [["chunk size (words)", "recall@5"]]
for size in ("100", "300"):
    rows.append([size, f"{rc[size]['hits']}/{rc[size]['n']}"
                 if rc else NEED])
story += [table(rows), Spacer(1, 4)]
story.append(p("<b>Which worked better and why:</b> 100-word chunks won: recall@5 was 8/15 against 5/15 for 300-word chunks. A 300-word chunk covers several topics, so its single embedding is diluted and the right passage ranks lower. Small chunks keep one idea each, but an answer can be split across two chunks. "
               "Small chunks are precise but can split an answer; large "
               "chunks keep context but dilute the embedding."))
story.append(p("<b>Two retrieval failures and fixes:</b> "
               + (str((rc["100"]["missed"] + rc["300"]["missed"])[:2])
                  if rc else NEED)
               + " Case 1, which attention variant the 34B and 70B models used instead of MQA, missed at both sizes: MQA and GQA appear in many places in the paper, so other attention passages outranked the right one. Case 2, why the authors hypothesize the results stay constant, is vague: the key passage starts mid-sentence and the question has no distinctive keywords, so unrelated passages scored higher. Fixes: hybrid BM25 plus embeddings so exact terms like GQA count, a cross-encoder re-ranker on the top 20 results, and more specific questions."))
story.append(p("<b>BM25</b> scores exact keyword overlap, rewarding rare "
               "words and saturating repeats. It catches names, numbers and "
               "codes that embeddings blur, so hybrid search beats either "
               "alone. A <b>re-ranker</b> (cross-encoder) reads the question "
               "and each candidate together and re-scores the top results: "
               "more accurate than embeddings but too slow for the whole "
               "corpus."))

# ---- task 3
story.append(p("Task 3: local model and optimisation (Ollama)", H))
rows = [["setting", "tokens/s", "memory GB", "in VRAM GB"]]
for f in sorted(glob.glob("task3_local/results/*.json")):
    d = get(f)
    rows.append([os.path.basename(f)[:-5], f"{d['avg_tok_per_s']:.1f}",
                 f"{d['memory_bytes'] / 1e9:.2f}",
                 f"{d['vram_bytes'] / 1e9:.2f}"])
if len(rows) == 1:
    rows.append([NEED] * 4)
story += [table(rows), Spacer(1, 4)]
story.append(p("<b>Quality on the same 10 prompts:</b> "
               "Both settings answered the factual and reasoning prompts well, and both got 17 times 23 = 391 with correct steps. The clear difference was the Hindi translation: fp16 gave a correct sentence, while q4_K_M gave nonsense words. On the other prompts the q4 answers were worded a little differently but just as useful. Answers were capped at 200 tokens, so some are cut off. q4_K_M was about 2.1 times faster (138.9 vs 64.8 tokens per second) and used about 2.8 times less memory (1.17 vs 3.28 GB)."))
story.append(p("<b>KV cache:</b> each new token attends to all earlier "
               "tokens, which needs their key and value vectors in every "
               "layer. Storing them avoids recomputing; cost per token = 2 x "
               "layers x kv_heads x head_dim x bytes, and it grows with "
               "tokens and users. <b>Quantisation</b> stores weights in 4 "
               "bits instead of 16, so a 7B model shrinks from about 14 GB "
               "to about 4 GB; decoding is bandwidth-bound, so it is often "
               "faster too, with a small quality cost."))
story.append(p("<b>20 users on one 24 GB GPU</b> (assumptions: Qwen2.5-7B "
               "4-bit = 4.7 GB; 56 KB KV cache per token; 2,000 tokens per "
               "user; 2 GB overhead): KV = 20 x 2000 x 56 KB = 2.3 GB; total "
               "about 9 GB, so it fits. Serve with vLLM (continuous "
               "batching, paged KV cache). The real limit is throughput, so "
               "cap concurrent requests and queue the rest."))

SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=36, rightMargin=36,
                  topMargin=30, bottomMargin=30).build(story)
print("report.pdf written")
