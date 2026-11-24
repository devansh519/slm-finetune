# Project Rules
- Goal: Fine-tune a small model (Qwen2.5-3B or 7B) to extract clean JSON and call tools accurately.
- Training runs on Google Colab (T4 GPU) using QLoRA (SFT then DPO).
- Testing & serving runs locally on my Windows laptop (RTX 4050 6GB) using Ollama + FastAPI.
- Always keep data splits separate: never mix training data with test data.