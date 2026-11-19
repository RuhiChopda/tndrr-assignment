import json

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Turn the request into JSON.\nRequest: {}\nJSON: "


def load(path):
    return [json.loads(line) for line in open(path)]
