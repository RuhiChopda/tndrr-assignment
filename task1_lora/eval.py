import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import NAME, PROMPT, load

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(
    NAME, torch_dtype=torch.float16).cuda()
test = load("data/test.jsonl")


def ask(text):
    ids = tok(PROMPT.format(text), return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=60, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:],
                      skip_special_tokens=True)


def parse(s):
    # the base model rambles, so just grab the first JSON object
    try:
        return json.JSONDecoder().raw_decode(s[s.index("{"):])[0]
    except ValueError:
        return None


res = {}


def score(name):
    valid, exact, misses = 0, 0, []
    for r in test:
        raw = ask(r["input"])
        got = parse(raw)
        valid += got is not None
        if got == json.loads(r["output"]):
            exact += 1
        else:
            misses.append({"input": r["input"], "want": r["output"],
                           "got": raw})
    n = len(test)
    print(f"{name}: valid JSON {valid}/{n}, exact match {exact}/{n}")
    res[name] = {"valid": valid, "exact": exact, "n": n}
    return misses


score("base")
model = PeftModel.from_pretrained(model, "out/lora")
misses = score("fine-tuned")
json.dump(misses[:10], open("misses.json", "w"), indent=2)
json.dump(res, open("results.json", "w"))
