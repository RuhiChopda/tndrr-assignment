LLM Engineering Experiments

A hands-on exploration of Large Language Model engineering, covering parameter-efficient fine-tuning, retrieval-augmented generation (RAG), and local model optimization.

This project explores how small language models can be adapted for structured tasks, how document retrieval systems can be implemented from scratch, and how quantization affects local inference performance.

Project Overview

The repository contains three independent experiments:

1. LoRA Fine-tuning

Fine-tuning Qwen2.5-0.5B-Instruct using Low-Rank Adaptation (LoRA) to convert natural-language instructions into structured JSON outputs.

Key concepts:

Parameter-efficient fine-tuning

Training and evaluation dataset generation

Base model vs. fine-tuned model comparison

LoRA and QLoRA memory considerations

Technologies: Python, PyTorch, Hugging Face, PEFT, LoRA

2. Retrieval-Augmented Generation from Scratch

Implementing a RAG pipeline without high-level RAG frameworks.

Key components:

Document processing and chunking

Text embeddings using BGE-small

Vector similarity search using FAISS

Retrieval evaluation using Recall@5

Local answer generation through Ollama

Technologies: Python, BGE-small, FAISS, Ollama

3. Local Model Benchmarking

Comparing local language model inference using FP16 and Q4 quantization.

Key concepts:

Model quantization

Inference performance benchmarking

Memory consumption comparison

KV cache memory estimation

Model size and performance trade-offs

Technologies: Python, Ollama, Qwen

Repository Structure

tndrr-assignment/
│
├── task1_lora/
│   ├── make_data.py
│   ├── train.py
│   ├── eval.py
│   └── mem_calc.py
│
├── task2_rag/
│   └── rag.py
│
├── task3_local/
│   ├── bench.py
│   └── kv_calc.py
│
├── run_all.ipynb
├── report.py
├── report.pdf
├── STUDY.md
├── requirements.txt
└── README.md

Getting Started

Installation

Clone the repository:

git clone https://github.com/RuhiChopda/tndrr-assignment.git
cd tndrr-assignment

Install dependencies:

pip install -r requirements.txt

Running the Experiments

Task 1 – LoRA Fine-tuning

cd task1_lora
python make_data.py
python train.py
python eval.py
python mem_calc.py

Task 2 – RAG Pipeline

Add a public PDF document of at least 30 pages and prepare the evaluation questions in questions.json.

python rag.py doc.pdf eval
python rag.py doc.pdf ask "Your question here"

Task 3 – Local Model Benchmarking

Ensure Ollama is installed and running.

ollama pull qwen2.5:1.5b-instruct-fp16
ollama pull qwen2.5:1.5b-instruct-q4_K_M

python bench.py qwen2.5:1.5b-instruct-fp16 qwen2.5:1.5b-instruct-q4_K_M
python kv_calc.py

Evaluation and Results

The experiments are evaluated using:

Fine-tuning: Base vs. fine-tuned model performance and failure cases.

RAG: Retrieval quality using Recall@5.

Quantization: Inference performance and memory requirements.

Actual experimental results, hardware specifications and observations should be documented here after running the experiments.

Key Learnings

The project explores:

How parameter-efficient fine-tuning adapts small language models.

How embeddings and vector similarity search support document retrieval.

How retrieval quality influences RAG responses.

How quantization affects model memory and inference.

Practical trade-offs involved in running language models locally.

Documentation

STUDY.md – Technical concepts and explanations.

run_all.ipynb – Notebook for running the experiments.

report.pdf – Experimental report.

Author

Ruhi Chopda

Software Engineering | Python | Generative AI | Backend Development

LinkedIn · GitHub
