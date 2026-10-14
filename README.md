<<<<<<< HEAD
# IMHear: Privacy-First Wearable Cognitive Memory Assistant

> *"Remember only what matters."*

IMHear is a local-first cognitive memory assistant that selectively converts spoken conversations into structured, searchable memory without relying on cloud services, external APIs, or continuous raw audio retention.

---

## 📌 Features & Pipeline Architecture

```
Audio Input (WAV / MP3 / FLAC)
        ↓
Audio Preprocessing (16kHz Mono Conversion)
        ↓
Speech-to-Text (Faster-Whisper Local Engine)
        ↓
Speaker Diarization (Pyannote Audio 3.1)
        ↓
Speaker / Text Alignment (Timestamp Overlap Math)
        ↓
Conversation Understanding (Gemma LLM via Ollama)
        ↓
Structured Memory (Summary, Tasks, Decisions, People, Deadlines)
        ↓
Persistent Local Database (SQLite)
        ↓
User Interface & Search (Streamlit Multi-Tab Dashboard)
```

1. **100% Local Processing**: All ML inference (STT, Diarization, LLM analysis) and SQLite database storage run entirely on your local machine.
2. **Resource-Efficient GPU/CPU Execution**: Optimized for NVIDIA RTX 3050 Laptop GPU (4GB VRAM) with automatic CPU fallback.
3. **Structured Memory Extraction**: Automatically extracts summary, category, 1-10 importance rating, tasks with assigned persons and deadlines, decisions, and people mentioned.
4. **Parametric Memory Search**: Search stored memories by keyword, category, importance threshold, or date.
5. **Real-time Benchmarking**: Measures step latencies, Real-Time Factor (RTF), system RAM, and peak GPU VRAM allocation.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- **Python 3.11** installed.
- **NVIDIA GPU** (Optional, RTX 3050 supported, CPU fallback built-in).
- **Ollama** installed locally ([ollama.ai](https://ollama.ai)).

### 2. Environment Setup
```powershell
# Create Python 3.11 Virtual Environment
py -3.11 -m venv .venv

# Activate Virtual Environment
.\.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA support
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### 3. Model Setup

#### Ollama Gemma LLM
Ensure Ollama is running and pull the Gemma model:
```bash
ollama pull gemma:2b
```

#### HuggingFace Token (Optional for Diarization)
Copy `.env.example` to `.env` and set your token:
```env
HF_TOKEN=your_huggingface_token_here
```

---

## 💻 Running the Laptop Prototype UI

Launch the Streamlit dashboard:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🧪 Running Unit Tests

To run the automated pytest test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

---

## 📊 Repository Architecture

```text
IMHear/
├── app.py                      # Streamlit UI Application Entry Point
├── config.py                   # Centralized Configuration & Environment Defaults
├── requirements.txt            # Python Dependencies
├── .env.example                # Environment Template
├── audio/
│   └── preprocessing.py        # 16kHz mono resampling & audio validation
├── stt/
│   └── whisper_engine.py       # Faster-Whisper local wrapper with CUDA fallback
├── diarization/
│   └── pyannote_engine.py      # Pyannote speaker diarization wrapper
├── pipeline/
│   ├── align.py                # Timestamp overlap speaker alignment logic
│   └── conversation.py         # 6-stage end-to-end conversation coordinator
├── llm/
│   └── gemma.py                # Ollama Gemma LLM memory extractor & JSON parser
├── memory/
│   ├── database.py             # SQLite database manager
│   ├── models.py               # Pydantic data schemas
│   └── search.py               # Parametric search & filter engine
├── utils/
│   └── benchmark.py            # Latency, RTF, RAM & VRAM profiler
└── tests/                      # Modular unit tests
```
=======
# IMHear
Major project for the final year 
>>>>>>> 2f3eadd43dde3c680d3daa16a7af71a783b6aaf5
