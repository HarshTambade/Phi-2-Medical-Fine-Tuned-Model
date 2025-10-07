# train.py
# Colab-friendly training script that demonstrates how to fine-tune with PEFT (LoRA) and bitsandbytes.
# WARNING: This script is a template. Adjust hyperparameters, dataset paths, and runtime options before running.
import os
import json
from datasets import Dataset
from transformers import AutoTokenizer
import torch

MODEL_NAME = "microsoft/phi-2"
DATA_PATH = os.path.join('data', 'sample_medical_qa.json')
OUTPUT_DIR = './phi2_medical_lora'

def load_data(path):
    with open(path) as f:
        raw = json.load(f)
    return Dataset.from_list(raw)

def make_prompt(example):
    instr = example.get('instruction','')
    inp = example.get('input','')
    out = example.get('output','')
    if inp:
        prompt = f"### Instruction:\n{instr}\n\n### Input:\n{inp}\n\n### Response:\n"

    else:

        prompt = f"### Instruction:\n{instr}\n\n### Response:\n"

    return prompt + out


def prepare_tokenized(ds, tokenizer, max_length=512):
    def fn(examples):
        texts = [make_prompt(ex) for ex in examples]
        return tokenizer(texts, truncation=True, padding='max_length', max_length=max_length)

    return ds.map(fn, batched=True, remove_columns=ds.column_names)


def main():
    print('Loading dataset...')

    ds = load_data(DATA_PATH)

    print('Loading tokenizer...')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenizer.pad_token = tokenizer.eos_token

    print('Tokenizing...')

    tok_ds = prepare_tokenized(ds, tokenizer)
    tok_ds.set_format(type='torch', columns=['input_ids','attention_mask'])

    # This template does not start actual training to avoid accidental long runs in CI.
    print('Tokenized dataset ready. To train, use the Colab QLoRA notebook or adapt this script with PEFT & Trainer.')

if __name__ == '__main__':
    main()
