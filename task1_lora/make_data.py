import json, os, random

random.seed(42)

tasks = ["call mom", "buy milk", "pay the rent", "water the plants",
         "send the report", "book a cab", "renew my passport",
         "feed the cat", "charge the laptop", "return the book",
         "back up the phone", "book train tickets", "clean the desk",
         "order groceries", "update my resume", "call the bank",
         "take the medicine", "print the tickets", "reset the router",
         "check the mail"]
people = ["Riya", "Aman", "Neha", "Karthik", "Sana", "Dev", "Isha",
          "Rohan", "Meera", "Arjun"]
whens = ["tomorrow at 5pm", "on Friday", "tonight", "next Monday",
         "in 2 hours", "on 3rd December", "at 9am", "this weekend"]

# phrasings the model sees while training
easy = {
    "reminder": ["remind me to {task} {when}",
                 "please remind me to {task} {when}",
                 "{when}, remind me to {task}"],
    "meeting": ["set up a meeting with {person} {when}",
                "schedule a call with {person} {when}",
                "book time with {person} {when}"],
    "note": ["note down: {task}", "save a note saying {task}",
             "write this down: {task}"],
}
# phrasings only used in the test set, to see how well it generalises
hard = {
    "reminder": ["don't let me forget to {task} {when}",
                 "ping me to {task} {when}"],
    "meeting": ["I need to catch up with {person} {when}",
                "get {person} and me together {when}"],
    "note": ["jot this down for later: {task}",
             "make a quick memo about {task}"],
}
keys = {"reminder": ["task", "when"], "meeting": ["person", "when"],
        "note": ["task"]}


def row(templates):
    kind = random.choice(list(keys))
    v = dict(task=random.choice(tasks), person=random.choice(people),
             when=random.choice(whens))
    said = random.choice(templates[kind]).format(**v)
    out = {"intent": kind, **{k: v[k] for k in keys[kind]}}
    return {"input": said, "output": json.dumps(out)}


def make(n, templates, banned=()):
    rows, seen = [], set(banned)
    while len(rows) < n:
        r = row(templates)
        if r["input"] not in seen:
            seen.add(r["input"])
            rows.append(r)
    return rows


def save(rows, path):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


os.makedirs("data", exist_ok=True)
train = make(450, easy)
test = make(70, easy, [r["input"] for r in train]) + make(30, hard)
random.shuffle(test)
save(train, "data/train.jsonl")
save(test, "data/test.jsonl")
print(len(train), "train,", len(test), "test")
