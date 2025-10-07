#🧠 Phi-2 Medical Fine-Tuned Model

This repository contains the fine-tuning pipeline, dataset preparation, and deployment steps for the model harshtambade/phi2-medical-finetuned, a domain-specialized variant of Microsoft’s Phi-2, fine-tuned on medical question–answering datasets like MedQuAD for better performance on clinical and healthcare-related reasoning tasks.

##🚀 Project Overview

The project demonstrates instruction fine-tuning (SFT) of a compact transformer model (Phi-2) for medical question answering and reasoning tasks.

Using Low-Rank Adaptation (LoRA) with 4-bit quantization, the model achieves strong performance on limited hardware (T4 GPU on Google Colab).

This repository includes:

✅ Dataset preprocessing and SFT conversion (medquad_to_sft)

✅ Quantized model loading via BitsAndBytes

✅ LoRA fine-tuning pipeline using Hugging Face Trainer

✅ Model push to Hugging Face Hub

✅ Inference testing via Hugging Face Inference API

##🧩 Tech Stack
Component	Technology
Model	microsoft/phi-2

Framework	🤗 Transformers, PEFT, BitsAndBytes
Quantization	4-bit NF4
Adapter	LoRA (r=16, α=32, dropout=0.05)
Training	Hugging Face Trainer
Environment	Google Colab (T4 GPU)
License	Apache 2.0
Deployment	Hugging Face Hub
🧬 Dataset

##Name: MedQuAD (Medical Question Answering Dataset)

The dataset contains medical questions and expert-verified answers from trusted sources like NIH and PubMed.

##📦 Dataset Format

Each data entry is converted into Instruction-Following format for fine-tuning:

{
  "instruction": "What causes high blood pressure?",
  "input": "",
  "output": "High blood pressure can be caused by genetics, poor diet, lack of exercise, and underlying medical conditions."
}

⚙️ Fine-tuning Pipeline
1️⃣ Environment Setup
!pip install transformers peft bitsandbytes datasets accelerate
!pip install huggingface_hub

2️⃣ Model Loading
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

3️⃣ LoRA Setup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    task_type="CAUSAL_LM",
    inference_mode=False,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05
)

model = get_peft_model(model, peft_config)

4️⃣ Training
from transformers import Trainer, TrainingArguments, default_data_collator

training_args = TrainingArguments(
    output_dir="./phi2_medical_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    remove_unused_columns=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=default_data_collator
)

trainer.train()

☁️ Pushing to Hugging Face Hub
from huggingface_hub import login
login("your_hf_token")

trainer.push_to_hub("harshtambade/phi2-medical-finetuned")


Once pushed, your model will be available at:
👉 https://huggingface.co/harshtambade/phi2-medical-finetuned

🧠 Inference Example
Using Python:
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

tokenizer = AutoTokenizer.from_pretrained("harshtambade/phi2-medical-finetuned")
model = AutoModelForCausalLM.from_pretrained("harshtambade/phi2-medical-finetuned", torch_dtype=torch.float16)

prompt = "Explain the causes of asthma in simple terms."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=150)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

📊 Results & Observations
Metric	Value
Training Epochs	3
GPU Used	T4 (Google Colab)
Model Size	~2.7B parameters (4-bit quantized)
Improvement	Better domain specificity in clinical QA tasks
📁 Repository Structure
phi2-medical-finetune/
│
├── medical_ai.ipynb             # Main training notebook
├── sft_data/                    # Converted dataset for SFT
├── phi2_medical_lora/           # LoRA output & checkpoints
├── README.md                    # Documentation
├── LICENSE                      # Apache 2.0 License
└── requirements.txt             # Dependencies

📜 License

This project is licensed under the Apache License 2.0.
You are free to use, modify, and distribute the code with attribution.

Copyright 2025 Harsh Tambade

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.

##🌟 Author
👨‍💻 Harsh Tambade
