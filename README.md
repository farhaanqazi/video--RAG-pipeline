# Video RAG Pipeline

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Architecture](https://img.shields.io/badge/architecture-RAG-orange)

A scalable, modular pipeline designed to implement **Retrieval-Augmented Generation (RAG)** on unstructured, long-form video streams. By coupling edge-level event detection with high-parameter Vision-Language Models (VLMs), this system efficiently indexes massive video datasets for natural language querying without the prohibitive compute costs of processing raw video via LLMs.

---

## 📌 Architecture Overview

The pipeline operates in a decoupled four-stage architecture:

1. **Event Filtration (`ingestion/`)**: Utilizes `YOLOv10n` to perform lightweight, localized frame analysis. Redundant or static frames are discarded, and active events are isolated into discreet chunks.
2. **Semantic Translation (`processing/`)**: Extracted event chunks are sampled and evaluated by a robust Vision-Language Model (`Qwen2.5-VL-72B` via OpenRouter API). The model translates pixel data into structured, descriptive JSON schema containing subjects, actions, and temporal data.
3. **Vector Ingestion (`storage/`)**: The structured semantic logs are embedded using the `BAAI/bge-m3` model and persisted into a local, high-performance `ChromaDB` vector database.
4. **Retrieval & Synthesis (`retrieval/`)**: User queries are embedded and mapped against the vector space using Cosine Similarity. The top semantic matches are injected into the context window of a local LLM (e.g., `Llama-3` via Ollama) to synthesize accurate, hallucination-free responses based strictly on the source video.

## 🚀 Key Features
- **Highly Efficient**: Only processes frames where motion/objects are detected, drastically reducing API and compute overhead.
- **VLM API Agnostic**: Designed around standard OpenAI SDK clients, allowing seamless swapping between OpenRouter, Groq, or proprietary endpoints.
- **100% Local Retrieval**: Embeddings and Vector DB run entirely locally, ensuring private and rapid query execution.

---

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/video-rag-pipeline.git
   cd video-rag-pipeline
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Configuration:**
   Create a `.env` file in the root directory and add your OpenRouter API key:
   ```env
   OPENROUTER_API_KEY="sk-or-v1-..."
   ```

---

## 💻 Usage

### Phase 1: Video Ingestion
Run the ingestion pipeline on a target video file. This will extract events, analyze them via the VLM, and populate the Vector DB.
```bash
python main.py ingest --source "path/to/video.mp4"
```

### Phase 2: Natural Language Querying
Ask contextual questions against the populated database.
```bash
python main.py query --question "Did a delivery driver drop off a package today?"
```

---

## 📂 Project Structure

```text
├── ingestion/            # YOLOv10n event detection and frame extraction
├── processing/           # VLM communication and JSON translation 
├── retrieval/            # Context synthesis and local LLM querying
├── storage/              # ChromaDB vector database management
├── main.py               # CLI orchestrator
└── requirements.txt      # Project dependencies
```
