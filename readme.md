# 🎬 Local AI Shorts Studio

A 100% local, privacy-first Python FastAPI microservice that generates high-resolution **9:16 vertical short-form videos** (YouTube Shorts, Reels, TikTok) end-to-end on consumer NVIDIA GPUs.

## ✨ Features & Architecture

The studio is built as a modular 4-file pipeline with automatic VRAM management so LLMs and diffusion models coexist smoothly on **12 GB VRAM**:

1. **`api_server.py` (FastAPI Orchestrator):** Exposes REST endpoints and Swagger UI (`/docs`) to trigger asynchronous video generation jobs and track progress.
2. **`rag_and_evals.py` (RAG + LLM-as-a-Judge):**
   - Uses local **Ollama** (`nomic-embed-text`) to retrieve matching viral script blueprints via RAG.
   - Generates structured hooks, scenes, and visual prompts using **`qwen2.5:14b`**.
   - Runs an automated **LLM-as-a-Judge** quality gate (requires score `>= 7/10` before rendering) and passes `keep_alive: 0` to immediately flush VRAM for the image pipeline.
3. **`audio_sfx_engine.py` (Voiceover & Procedural Foley):**
   - Synthesizes expressive narration via `edge-tts` (`en-US-AndrewMultilingualNeural`).
   - Generates crisp, procedural WAV sound effects (`boom`, `whoosh`, `pop`) from scratch using `NumPy` and `SciPy`.
4. **`media_renderer.py` (SDXL + MoviePy v2 Compositor):**
   - Renders crisp `768x1344` (9:16) frames locally using **`RunDiffusion/Juggernaut-XL-v9`** (`fp16` safetensors on CUDA).
   - Composites dynamic 4-way camera pans, impact screen shakes, `Pillow` Impact-style burned-in captions, and background music (`bg_music.mp3` mixed at 12% volume).

---

## 🛠️ Hardware & Prerequisites

- **GPU:** NVIDIA GPU with 12 GB+ VRAM (Tested on **NVIDIA GeForce RTX 5070**, Blackwell `sm_120`).
- **Python:** 64-bit **Python 3.12+**
- **Ollama:** Installed locally with `nomic-embed-text` and `qwen2.5:14b`.

---

## 🚀 Quickstart Setup

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com
cd local-ai-shorts-studio
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate
```

### 2. Install PyTorch (CUDA) & Dependencies
For **RTX 50-series (Blackwell)** GPUs, install PyTorch with CUDA 12.8+ support first:
```bash
pip install torch torchvision torchaudio --index-url https://pytorch.org
pip install -r requirements.txt
```

### 3. Pull Local Ollama Models
```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:14b
```

### 4. Add Background Music
Place any royalty-free audio track named **`bg_music.mp3`** in the root folder (`local-ai-shorts-studio/bg_music.mp3`).

### 5. Run the API Server
```bash
uvicorn api_server:app --reload
```
Open **`http://127.0.0`** in your browser to submit a topic and generate a 9:16 MP4 short.
