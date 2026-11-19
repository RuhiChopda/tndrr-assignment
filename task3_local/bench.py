import json, os, sys, urllib.request

URL = "http://localhost:11434/api/"
prompts = [p.strip() for p in open("prompts.txt") if p.strip()]
os.makedirs("results", exist_ok=True)


def call(path, body=None):
    data = json.dumps(body).encode() if body else None
    return json.load(urllib.request.urlopen(
        urllib.request.Request(URL + path, data)))


for model in sys.argv[1:]:
    call("generate", {"model": model, "prompt": "hi", "stream": False})
    runs = []
    for p in prompts:
        r = call("generate", {
            "model": model, "prompt": p, "stream": False,
            "options": {"temperature": 0, "num_predict": 200}})
        runs.append({"prompt": p, "answer": r["response"],
                     "tok_per_s": r["eval_count"] / r["eval_duration"] * 1e9})
    loaded = call("ps")["models"][0]  # memory while the model is still loaded
    avg = sum(r["tok_per_s"] for r in runs) / len(runs)
    print(f"{model}: {avg:.1f} tok/s, "
          f"{loaded['size'] / 1e9:.2f} GB, "
          f"{loaded['size_vram'] / 1e9:.2f} GB in VRAM")
    call("generate", {"model": model, "keep_alive": 0})  # unload it
    out = {"avg_tok_per_s": avg, "memory_bytes": loaded["size"],
           "vram_bytes": loaded["size_vram"], "runs": runs}
    name = model.replace(":", "_").replace("/", "_")
    json.dump(out, open(f"results/{name}.json", "w"), indent=2)
