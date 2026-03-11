# LLM Fine-Tuning & Deployment Platform

End-to-end platform for fine-tuning and deploying Large Language Models using **LoRA/QLoRA** with the Hugging Face ecosystem.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-Apache_2.0-green)

---

## Architecture

```mermaid
graph LR
    A[Dataset<br/>HF Hub / Local] --> B[Preprocessor<br/>Prompt Templates]
    B --> C[Fine-Tuner<br/>LoRA / QLoRA]
    C --> D[Model Registry<br/>Versioning]
    C --> E[W&B<br/>Experiment Tracking]
    D --> F[vLLM Engine]
    D --> G[Triton Server]
    F --> H[FastAPI<br/>OpenAI-Compatible API]
    G --> H
    H --> I[Docker / K8s<br/>Production Deploy]
```

## Features

- **Fine-Tuning**: LoRA/QLoRA via `peft` + `trl` SFTTrainer, with gradient checkpointing and mixed precision
- **Data Pipeline**: HF Hub & local file ingestion, built-in prompt templates (Alpaca, ChatML, Llama, Instruct)
- **Experiment Tracking**: Weights & Biases integration with custom callbacks
- **Evaluation**: Perplexity, BLEU, ROUGE + RAG evaluation via Ragas
- **Model Registry**: Local versioning with LoRA merge and HF Hub push
- **Inference**: vLLM (high-throughput) and NVIDIA Triton (multi-framework)
- **API**: FastAPI with OpenAI-compatible `/v1/completions` and `/v1/chat/completions`
- **Deployment**: Docker images, docker-compose, Kubernetes manifests with HPA

---

## Quick Start

### 1. Install

```bash
# Clone and install
git clone <repo-url> && cd llm-tune-deploy
pip install -e ".[all]"

# Copy environment template
cp .env.example .env
# Edit .env with your WANDB_API_KEY and HF_TOKEN
```

### 2. Fine-Tune

```bash
# Edit configs as needed, then run:
python scripts/train.py \
  --config configs/training_config.yaml \
  --data-config configs/data_config.yaml
```

### 3. Evaluate

```bash
python scripts/evaluate.py \
  --model-path ./outputs/final_model \
  --eval-data data/eval.json \
  --metrics perplexity bleu rouge
```

### 4. Export & Merge LoRA

```bash
python scripts/export_model.py \
  --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter-path ./outputs/final_model \
  --output-path ./models/merged \
  --register --model-name my-model
```

### 5. Serve

```bash
# Start the inference API
python scripts/serve.py --config configs/inference_config.yaml

# Test it
curl http://localhost:8000/health
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## Configuration

| Config File | Purpose |
|---|---|
| `configs/training_config.yaml` | Model, LoRA params, training hyperparams, W&B |
| `configs/data_config.yaml` | Dataset source, prompt template, tokenization |
| `configs/inference_config.yaml` | Engine (vLLM/Triton), generation params, server |

---

## Docker Deployment

```bash
# Build images
docker build -f docker/Dockerfile.train -t llm-train .
docker build -f docker/Dockerfile.serve -t llm-serve .

# Run with docker-compose (GPU required)
cd docker && docker-compose up
```

## Kubernetes Deployment

```bash
# Apply manifests
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```

---

## Project Structure

```
├── configs/                 # YAML configs
├── src/
│   ├── data/                # Dataset loading, preprocessing, templates
│   ├── training/            # LoRA/QLoRA config, SFTTrainer, callbacks
│   ├── evaluation/          # Metrics, Ragas, benchmarking
│   ├── registry/            # Model versioning and Hub push
│   ├── inference/           # vLLM and Triton engines
│   └── api/                 # FastAPI endpoints
├── scripts/                 # CLI entry points
├── triton/                  # Triton model repository
├── docker/                  # Dockerfiles and compose
├── k8s/                     # Kubernetes manifests
└── tests/                   # Test suite
```

## Tech Stack

**Training**: Hugging Face Transformers, PEFT, TRL, Accelerate, BitsAndBytes  
**Inference**: vLLM, NVIDIA Triton  
**API**: FastAPI, Uvicorn  
**Tracking**: Weights & Biases, Ragas  
**Deployment**: Docker, Kubernetes  

---

## License

Apache 2.0