# inference_test.py
# Simple script to test inference from the Hugging Face Hub.
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

HF_MODEL = os.environ.get('HF_MODEL', 'harshtambade/phi2-medical-finetuned')


def main():
    print('Loading model:', HF_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL)
    prompt = 'What are symptoms of hypertension?'
    inputs = tokenizer(prompt, return_tensors='pt')
    out = model.generate(**inputs, max_new_tokens=120)
    print(tokenizer.decode(out[0], skip_special_tokens=True))

if __name__ == '__main__':
    main()
