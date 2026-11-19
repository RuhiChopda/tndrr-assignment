import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForSeq2Seq)
from common import NAME, PROMPT, load

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.print_trainable_parameters()


def encode(row):
    # loss only on the answer, not on the prompt
    p = tok(PROMPT.format(row["input"]))["input_ids"]
    a = tok(row["output"] + tok.eos_token)["input_ids"]
    return {"input_ids": p + a, "attention_mask": [1] * (len(p) + len(a)),
            "labels": [-100] * len(p) + a}


data = Dataset.from_list(load("data/train.jsonl"))
data = data.map(encode, remove_columns=["input", "output"])

args = TrainingArguments(
    "out", num_train_epochs=2, learning_rate=2e-4,
    per_device_train_batch_size=16, logging_steps=10,
    save_strategy="no", fp16=torch.cuda.is_available(), report_to=[])
Trainer(model=model, args=args, train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True)).train()
model.save_pretrained("out/lora")
