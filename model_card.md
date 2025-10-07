---
license: apache-2.0
language:
  - en
datasets:
  - PubMedQA
  - MedQuAD
  - sample_medical_qa.json (demo)
base_model: microsoft/phi-2
pipeline_tag: text-generation
library_name: transformers
tags:
  - medical
  - healthcare
  - fine-tuning
  - phi-2
metrics:
  - training_loss
  - validation_loss
---

# Phi-2 Medical Fine-tuned Model

This repository contains training code and a small demo dataset for fine-tuning **microsoft/phi-2** on biomedical Q&A using LoRA and 4-bit quantization.

See README.md for usage instructions.
