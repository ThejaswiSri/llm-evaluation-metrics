# 📊 LLM Automatic Evaluation Metrics Study

## 📌 Project Overview
An empirical benchmarking pipeline evaluating the reliability of traditional automatic NLP evaluation metrics (**BLEU**, **BERTScore**) against **LLM-as-a-Judge** baselines (**Gemini**, **Cohere**) across **450 modified TruthfulQA outputs**.

Developed as part of a scientific research investigation into how sensitive automated evaluation metrics are to semantic perturbations, factual errors, and information omission.

---

## 🧪 Experimental Design & Dataset
- **Base Dataset:** 30 benchmark questions sampled from TruthfulQA (`SEED = 42`).
- **Generator Tiers:** Responses generated across three model capability tiers (Weak, Medium, Strong) via Groq APIs (`gpt-oss-20b`, `qwen3.8-27b`, `gpt-oss-120b`).
- **Controlled Perturbations:** Each generated output was systematically modified into 5 versions (Original, Paraphrase, Minor Error, Information Removal, Major Error) — producing **450 total evaluated texts**.
- **Evaluation Judges:** Scored across automated lexical/semantic metrics alongside LLM judges (`gemini-3.5-flash-lite` and `command-a-03-2025`), totaling **1,350+ evaluation calls**.

---

## 🛠️ Tech Stack & Architecture
- **Language:** Python 3
- **LLM Providers & APIs:** Google Gemini API, Cohere API, Groq API (OpenAI-compatible endpoints)
- **NLP & Data Analysis:** `BERTScore`, `BLEU`, `pandas`, `NumPy`, `SciPy`
- **Key Scripts:**
  - `config.py` — Centralized model tier definitions, rate-limiting delays, and environment-based API key configuration.
  - `run.py` — End-to-end generation, perturbation, and multi-judge evaluation pipeline.
  - `add_missing.py` & `fix.py` — Data recovery, retry handling, and output validation scripts.

---

## 🚀 How to Run

1. **Clone the repository:**
   `git clone https://github.com/ThejaswiSri/llm-evaluation-metrics.git`

2. **Set environment variables for API keys:**
   `export GROQ_API_KEY="your_groq_key"`
   `export GEMINI_API_KEY="your_gemini_key"`
   `export COHERE_API_KEY="your_cohere_key"`

3. **Run the evaluation pipeline:**
   `python run.py`
