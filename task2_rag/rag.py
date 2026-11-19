import json, sys, urllib.request
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


def read(path):
    if path.endswith(".txt"):
        return open(path).read()
    return " ".join(p.extract_text() or "" for p in PdfReader(path).pages)


def chunk(text, size, overlap=40):
    words = text.split()
    return [" ".join(words[i:i + size])
            for i in range(0, len(words), size - overlap)]


def build(chunks):
    vecs = embedder.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def search(index, chunks, question, k=5):
    q = embedder.encode([question], normalize_embeddings=True)
    return [chunks[i] for i in index.search(q, k)[1][0]]


def answer(question, passages, model="qwen2.5:1.5b"):
    prompt = ("Answer using only this context.\n\n" + "\n---\n".join(passages)
              + f"\n\nQuestion: {question}\nAnswer:")
    body = json.dumps({"model": model, "prompt": prompt, "stream": False})
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 body.encode())
    return json.load(urllib.request.urlopen(req))["response"]


def evaluate(text, questions, size):
    chunks = chunk(text, size)
    index = build(chunks)
    hits, missed = 0, []
    for item in questions:
        found = search(index, chunks, item["question"])
        if any(" ".join(item["passage"].split()) in c for c in found):
            hits += 1
        else:
            missed.append(item["question"])
    print(f"chunk size {size}: recall@5 = {hits}/{len(questions)}")
    out = json.load(open("recall.json")) if size != 100 else {}
    out[str(size)] = {"hits": hits, "n": len(questions), "missed": missed}
    json.dump(out, open("recall.json", "w"), indent=2)
    for q in missed:
        print("  missed:", q)


if __name__ == "__main__":
    text = read(sys.argv[1])
    if sys.argv[2] == "eval":
        questions = json.load(open("questions.json"))
        for size in (100, 300):
            evaluate(text, questions, size)
    else:
        chunks = chunk(text, 200)
        found = search(build(chunks), chunks, sys.argv[3])
        print(answer(sys.argv[3], found))
