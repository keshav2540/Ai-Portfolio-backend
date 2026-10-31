# AI Portfolio & Resume Intelligence System

[![Frontend Deployment](https://img.shields.io/badge/Frontend-Vercel-black?style=for-the-badge&logo=vercel)](https://ai-protfolio-eta.vercel.app/)
[![Backend Deployment](https://img.shields.io/badge/Backend-Render-46E3B7?style=for-the-badge&logo=render)](https://render.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React_18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Groq Cloud](https://img.shields.io/badge/Groq_Cloud-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com/)
[![Qdrant Vector DB](https://img.shields.io/badge/Qdrant-Cloud_Vector_DB-DC2626?style=for-the-badge)](https://qdrant.tech/)
[![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas_4.18-47A248?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/atlas)

A full-stack, AI-powered interactive portfolio and recruitment intelligence platform. The system features a modern Bento-grid dashboard, real-time token-by-token streaming chat grounded in verified resume data via Qdrant Cloud RAG, and a multimodal Role Fit Evaluator capable of parsing job descriptions from PDFs (native & scanned), Word documents (DOCX), and images (PNG, JPG, WEBP) using Groq Vision AI.

---

## 📑 Table of Contents

- [Live Demos & URLs](#-live-demos--urls)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
  - [1. Interactive Bento Grid Dashboard](#1-interactive-bento-grid-dashboard)
  - [2. Dual Independent Column Scrolling](#2-dual-independent-column-scrolling)
  - [3. Conversational RAG Chatbot](#3-conversational-rag-chatbot)
  - [4. Multimodal Role Fit & Resume Matcher](#4-multimodal-role-fit--resume-matcher)
  - [5. Resilient Groq LLM Adapter](#5-resilient-groq-llm-adapter)
- [Comprehensive Tech Stack](#-comprehensive-tech-stack)
- [Project Directory Structure](#-project-directory-structure)
- [Local Development Setup](#-local-development-setup)
  - [Prerequisites](#prerequisites)
  - [Backend Setup (FastAPI)](#backend-setup-fastapi)
  - [Frontend Setup (React + Vite)](#frontend-setup-react--vite)
- [API Reference](#-api-reference)
- [Deployment Configuration](#-deployment-configuration)
  - [Render (Backend Web Service)](#render-backend-web-service)
  - [Vercel (Frontend SPA)](#vercel-frontend-spa)
- [Environment Variables](#-environment-variables)
- [Testing & Verification](#-testing--verification)

---

## 🌐 Live Demos & URLs

| Component / Project | Live URL | Tech Highlights |
|---------------------|----------|-----------------|
| **AI Portfolio (This App)** | [ai-protfolio-eta.vercel.app](https://ai-protfolio-eta.vercel.app/) | React 18, FastAPI, Groq LLM, Qdrant RAG |
| **Attires — Customer Portal** | [attires-frontend-customers.vercel.app](https://attires-frontend-customers.vercel.app/) | MERN, Razorpay, Google OAuth, MCP Server |
| **Attires — Operations Platform** | [attires-operational-plafrom.vercel.app](https://attires-operational-plafrom.vercel.app/login) | React, Node.js, Express, MongoDB Atlas |
| **Airbnb (Wanderlust) Backend** | [airbnb-backend-v1gx.onrender.com](https://airbnb-backend-v1gx.onrender.com/listings) | Node.js, Express, MongoDB, Mapbox, Cloudinary |

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend Client (React 18 + Vite on Vercel)"]
        UI["Bento Dashboard & Profile"]
        ChatUI["Streaming Chat Interface"]
        MatcherUI["Multimodal Matcher (PDF/DOCX/Images)"]
    end

    subgraph Gateway["Backend Service (FastAPI on Render)"]
        API["FastAPI Application (Uvicorn)"]
        CORS["CORS & Rate Limiter (OPTIONS-exempt)"]
        LLMAdapter["Groq LLM Engine (LangChain ChatGroq)"]
        DocParser["JD Multimodal Parser (PDF, DOCX, Vision OCR)"]
        RAGRetriever["Semantic RAG Engine"]
    end

    subgraph ExternalAI["AI & Cloud Inference"]
        GroqPrimary["Groq Cloud: Llama 3.3 70B Versatile"]
        GroqFallback["Groq Cloud: Llama 3.1 8B Instant"]
        GroqVision["Groq Vision: Qwen 3.8 27B OCR"]
        GeminiEmbed["Google Gemini REST: gemini-embedding-001 (768-dim)"]
    end

    subgraph Storage["Databases & Storage"]
        Qdrant["Qdrant Cloud Cluster (resume_knowledge: 14 Chunks)"]
        Mongo["MongoDB Atlas (Sessions & Match History)"]
    end

    UI --> CORS
    ChatUI -- "POST /api/chat/stream" --> API
    MatcherUI -- "POST /api/match (file/text)" --> API

    API --> LLMAdapter
    API --> DocParser
    API --> RAGRetriever

    DocParser -- "Extract Scanned/Image" --> GroqVision
    LLMAdapter -- "Primary Stream" --> GroqPrimary
    LLMAdapter -- "Fallback on Error" --> GroqFallback
    RAGRetriever -- "Vector Search" --> Qdrant
    RAGRetriever -- "Embed Query" --> GeminiEmbed
    API -- "Store History & Matches" --> Mongo
```

---

## ✨ Key Features

### 1. Interactive Bento Grid Dashboard
- **Glassmorphic Bento Layout**: Built with custom dark theme tokens (`#0d0e11` background, `#17181c` cards, and `#d97706` amber accents).
- **Hero & Identity**: Real-time developer title, current academic status, and contact badges.
- **Featured Project Showcase**: Displays 4 major live projects with direct visual previews.
- **Instant Click/Tap Redirection**: Each project thumbnail is wrapped in an accessible anchor link (`target="_blank"`, `rel="noopener noreferrer"`) with pointer-event protection for mobile tap interactions and smooth scale hover transitions (`scale(1.03)`).
- **Prompt Topic Triggers**: Clicking project headings passes pre-configured contextual prompts directly into the AI chat interface.

### 2. Dual Independent Column Scrolling
- **Desktop Viewport**: The Left Column (Bento Profile) and Right Column (Chat / Matcher) scroll completely independently of each other. The outer browser window is pinned (`100dvh`), eliminating redundant double scrollbars.
- **Pinned Chat Controls**: Chat header and the bottom prompt composer remain permanently fixed while message threads scroll smoothly in between.
- **Responsive Stacking**: On tablet and mobile viewports ($\le 960\text{px}$), the grid automatically stacks vertically and restores standard touch-friendly page scrolling (`min-height: 100dvh`, `overflow-y: auto`, `touch-action: pan-y`).

### 3. Conversational RAG Chatbot
- **Token-by-Token Streaming**: Uses Server-Sent Events (SSE) and HTTP chunked transfer encoding via `/api/chat/stream` for instant, typing-effect responses.
- **Grounded Resume Knowledge**: Retrieves the top-5 semantic vectors from Qdrant Cloud to prevent hallucination and guarantee factual answers regarding projects, tech stack, and experience.
- **Contextual Query Reformulation**: Preserves the last 6 turns of dialogue from MongoDB to resolve conversational references (e.g., *"What did he use to build it?"*).
- **10-Minute Response Cache**: Identical queries are served directly from an in-memory cache, reducing API latency to under 2ms.

### 4. Multimodal Role Fit & Resume Matcher
- **Multiformat Ingestion**: Evaluates candidate fit against job postings submitted as:
  - **Raw Text**: Pasted plain text requirements.
  - **PDF Documents**: Direct text-layer extraction with automatic fallback to Vision OCR for scanned pages.
  - **Word Documents (DOCX)**: Complete parsing of standard body paragraphs and structured table cells.
  - **Images**: PNG, JPG, JPEG, and WEBP job postings parsed through Groq Vision AI (`qwen/qwen3.8-27b`) with automatic Pillow dimensional normalization ($\ge 32\times 32\text{px}$).
- **Multi-JD Handling**: If an uploaded file contains multiple job descriptions, the matcher automatically isolates the primary job description and appends an informative notification:
  `"Multiple job descriptions found, matched against the first one."`
- **Output Metrics**: Returns a numeric match score (0–100), categorization verdict (`fit`, `partial`, `not_fit`), bulleted matched competencies, missing skills, and detailed recruiter reasoning.

### 5. Resilient Groq LLM Adapter
- **Zero Gemini LLM Overhead**: Eliminated Google Gemini 429 rate limit and 503 overload crashes by routing all generative tasks to Groq Cloud.
- **Automatic Fallback Chain**:
  $$\text{Primary: } \texttt{llama-3.3-70b-versatile} \xrightarrow{\text{on 429/503/timeout}} \text{Fallback: } \texttt{llama-3.1-8b-instant}$$
- **Mid-Stream Interruption Protection**: If streaming has already begun yielding tokens to the client, model switching is disabled to prevent duplicate or conflicting text in the user interface.
- **JSON Mode with Self-Healing**: Enforces strict JSON output schemas (`response_format: {"type": "json_object"}`) with silent fallback to standard parsing and token-boosted retries if reasoning models exhaust token allocations.

---

## 🛠️ Comprehensive Tech Stack

### Frontend Architecture
| Technology | Version | Purpose |
|------------|---------|---------|
| **React** | `^18.3.1` | UI component tree, state management, and streaming consumers |
| **Vite** | `^5.4.0` | Next-generation frontend tooling and production bundler |
| **Vanilla CSS3** | — | Modular glassmorphism, responsive CSS Grid, Flexbox, custom scrollbars |
| **Bricolage Grotesque** | Webfont | Primary display and heading typography |
| **IBM Plex Sans** | Webfont | Clean, high-legibility body typography |

### Backend Architecture
| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | `3.11.10` | Core backend runtime environment |
| **FastAPI** | `^0.115.0` | Asynchronous high-performance REST and streaming framework |
| **Uvicorn** | `^0.32.0` | Lightning-fast ASGI production web server |
| **Pydantic** | `^2.10.0` | Type-safe request/response validation and schema enforcement |
| **python-multipart** | `^0.0.12` | Secure multipart form-data handling for file uploads |

### AI, LLM & RAG Pipeline
| Technology | Specification | Purpose |
|------------|---------------|---------|
| **LangChain Groq** | `^1.1.3` | Orchestration layer for Groq chat completions and streaming |
| **Groq SDK** | `^0.37.0` | Official client for Groq Cloud API access |
| **Groq Primary Model** | `llama-3.3-70b-versatile` | Ultra-fast reasoning and response generation |
| **Groq Fallback Model** | `llama-3.1-8b-instant` | High-availability fallback model |
| **Groq Vision Model** | `qwen/qwen3.8-27b` | Multimodal OCR text extraction from job posting images |
| **Google Embeddings** | `models/gemini-embedding-001` | 768-dimensional vector representations for resume content |
| **Qdrant Client** | `^1.12.0` | Vector similarity search engine running on Qdrant Cloud |

### Data Storage & Document Processing
| Technology | Purpose |
|------------|---------|
| **Qdrant Cloud** | Managed vector database hosting the 14 semantic chunks in `resume_knowledge` |
| **MongoDB Atlas** | Managed NoSQL database storing user chat sessions and job match histories |
| **PyMongo** (`^4.10.0`) | Python driver for MongoDB Atlas interaction |
| **PyPDF** (`^5.1.0`) | PDF text and embedded image extraction |
| **python-docx** (`^1.1.2`) | Microsoft Word (.docx) document and table parser |
| **Pillow** (`^11.0.0`) | Image processing, conversion, and dimensional scaling |

---

## 📂 Project Directory Structure

```text
Ai-Portfolio/
├── Ai-Portfolio/                   # Backend Application (FastAPI)
│   ├── Procfile                    # Render Web Service process definition
│   ├── render.yaml                 # Render infrastructure-as-code blueprint
│   ├── pyproject.toml              # Project dependencies and packaging
│   ├── requirements.txt            # Pinned production dependencies (exported via uv)
│   ├── uv.lock                     # Deterministic build lockfile
│   ├── .python-version             # Python version pin (3.11.10)
│   ├── .env.example                # Template for backend environment variables
│   ├── .gitignore                  # Git ignore rules for secrets and build artifacts
│   ├── main.py                     # FastAPI entrypoint, middleware, and route handlers
│   ├── llm.py                      # Groq LLM adapter with streaming and fallback
│   ├── embeddings.py               # 768-dim Gemini embeddings client for Qdrant
│   ├── rag.py                      # Semantic chunking, indexing, and vector retrieval
│   ├── matcher.py                  # Job description requirement extraction and scoring
│   ├── jd_parser.py                # Multi-format parser (PDF, DOCX, and Vision OCR)
│   ├── store.py                    # MongoDB Atlas session memory and match storage
│   ├── ingest.py                   # One-time CLI tool for vectorizing resume.txt
│   ├── test_suite.py               # 21 comprehensive unit tests
│   └── resume.txt                  # Ground truth resume data (git-ignored)
│
└── ai-portfolio-frontend/          # Frontend Application (React + Vite)
    ├── package.json                # Frontend dependencies and npm scripts
    ├── package-lock.json           # Lockfile for reproducible npm installs
    ├── vite.config.js              # Vite configuration and local development proxy
    ├── vercel.json                 # Vercel deployment and routing rules
    ├── index.html                  # HTML5 template with Google Webfonts
    ├── public/                     # Static media assets
    │   ├── customer-front.png      # Attire customer storefront preview
    │   ├── ops.png                 # Attire operations portal preview
    │   ├── airbnb.png              # Airbnb backend project preview
    │   ├── ai-portfolio.png        # AI portfolio preview
    │   └── image.png               # Developer profile photo
    └── src/                        # React source code
        ├── main.jsx                # Application DOM root mount
        ├── App.jsx                 # Top-level state and column grid container
        ├── App.css                 # Global layout, variables, and dual scrolling
        ├── api.js                  # Fetch wrapper for chat, stream, match, and history
        └── components/
            ├── BentoProfile/       # Bento profile column, cards, and project grid
            │   ├── BentoProfile.jsx
            │   └── BentoProfile.css
            ├── Chat/               # Interactive streaming chat interface
            │   ├── Chat.jsx
            │   └── Chat.css
            ├── Matcher/            # Multimodal role fit file dropzone and results
            │   ├── Matcher.jsx
            │   └── Matcher.css
            └── Gauge/              # Animated SVG score gauge indicator
                ├── Gauge.jsx
                └── Gauge.css
```

---

## 💻 Local Development Setup

### Prerequisites
- **Python**: Version `3.10` or `3.11`
- **Node.js**: Version `18.x` or `20.x`
- **npm** or **pnpm**
- **Git**
- Active API keys for **Groq Cloud**, **Google AI Studio** (for embeddings), **Qdrant Cloud**, and **MongoDB Atlas**.

---

### Backend Setup (FastAPI)

1. **Navigate to the backend directory**:
   ```bash
   cd Ai-Portfolio
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # On macOS/Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # On Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and provide your credentials (see [Environment Variables](#-environment-variables)).

5. **Ingest your resume into Qdrant Cloud**:
   ```bash
   python ingest.py
   ```
   *Expected output: `[Success] Ingested 14 semantic chunks into Qdrant vector database.`*

6. **Start the API server**:
   ```bash
   uvicorn main:app --reload --port 8000
   ```
   - Interactive Swagger API Documentation: `http://localhost:8000/docs`
   - Health Check: `http://localhost:8000/`

---

### Frontend Setup (React + Vite)

1. **Navigate to the frontend directory**:
   ```bash
   cd ../ai-portfolio-frontend
   ```

2. **Install node dependencies**:
   ```bash
   npm install
   ```

3. **Configure local environment (optional)**:
   By default, local development uses the Vite proxy to forward `/api` requests to `http://localhost:8000`. To point to a custom or deployed backend:
   ```bash
   echo "VITE_API_URL=http://localhost:8000" > .env.local
   ```

4. **Start the local development server**:
   ```bash
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.

---

## 📡 API Reference

### Health & Diagnostics
- `GET /` — Returns service status, online flag, and documentation paths.
- `GET /api/rag/status` — Returns Qdrant Cloud index status and active retrieval mode.

### Conversational Chat
- `POST /api/chat` — Non-streaming conversational endpoint.
  ```json
  // Request
  {
    "session_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "message": "What backend technologies does Keshav use?"
  }
  // Response
  {
    "reply": "Keshav primarily works with Python (FastAPI), Node.js, Express..."
  }
  ```
- `POST /api/chat/stream` — Streaming endpoint yielding token chunks formatted as raw text stream.

### Job Description Matcher
- `POST /api/match` — Multipart form-data endpoint accepting either `file` (PDF, DOCX, PNG, JPG, WEBP) or `jd_text` (raw string).
  ```json
  // Response
  {
    "score": 85,
    "verdict": "fit",
    "matched": ["Python", "FastAPI", "MongoDB", "Qdrant"],
    "missing": ["Kubernetes"],
    "reason": "The candidate has built production-grade full-stack and GenAI applications...",
    "jd_preview": "Looking for a Backend AI Engineer with FastAPI and Vector DB experience...",
    "note": null
  }
  ```

### Session History
- `GET /api/history?session_id=<UUID>` — Retrieves persistent chat history for the given session.

---

## 🚀 Deployment Configuration

### Render (Backend Web Service)
The repository includes a declarative [`render.yaml`](file:///c:/Users/HP/OneDrive/Desktop/ai powered resume chatbot/Ai-Portfolio/Ai-Portfolio/render.yaml) blueprint:
1. In the **Render Dashboard**, click **New + > Blueprint**.
2. Connect your backend GitHub repository.
3. Render automatically provisions the service with:
   - **Runtime**: `Python 3.11.10`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Healthcheck Path**: `/`
4. Provide the secret environment variables via the Render UI.

### Vercel (Frontend SPA)
The frontend includes [`vercel.json`](file:///c:/Users/HP/OneDrive/Desktop/ai powered resume chatbot/Ai-Portfolio/ai-portfolio-frontend/vercel.json) configured for single-page application (SPA) client-side routing:
1. Import `ai-portfolio-frontend` into **Vercel**.
2. Set Framework Preset to **Vite**.
3. Add the Environment Variable:
   - `VITE_API_URL`: Your deployed Render backend URL (e.g., `https://ai-portfolio-backend.onrender.com`).
4. Click **Deploy**.

---

## 🔐 Environment Variables

### Backend Configuration (`Ai-Portfolio/.env`)

| Variable | Required | Default | Description |
|----------|:--------:|---------|-------------|
| `GROQ_API_KEY` | **Yes** | — | Groq Cloud API Key (`gsk_...`) |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Primary generation model |
| `GROQ_FALLBACK_MODEL` | No | `llama-3.1-8b-instant` | Automatic failover model |
| `GROQ_VISION_MODEL` | No | `qwen/qwen3.8-27b` | Multimodal OCR model for job posting images |
| `gemini_api_key` | **Yes** | — | Google API key used for 768-dim Qdrant embeddings |
| `EMBEDDING_MODEL` | No | `models/gemini-embedding-001` | Embedding model identifier |
| `EMBEDDING_DIM` | No | `768` | Vector dimension size |
| `Qdrant_url` | **Yes** | — | Qdrant Cloud cluster endpoint |
| `Qdrant_api_key` | **Yes** | — | Qdrant Cloud API Key |
| `MONGO_URI` | **Yes** | — | MongoDB Atlas connection string |
| `DB_NAME` | No | `ai_portfolio` | MongoDB database name |
| `FRONTEND_ORIGIN` | No | `http://localhost:5173` | Allowed CORS origins (comma-separated for multiple) |
| `INGEST_ADMIN_KEY` | No | — | Secret token for `/api/rag/ingest` |

### Frontend Configuration (`ai-portfolio-frontend/.env`)

| Variable | Required | Default | Description |
|----------|:--------:|---------|-------------|
| `VITE_API_URL` | No | `""` (proxies to `/api`) | Base URL of the deployed FastAPI backend |

---

## 🧪 Testing & Verification

The backend includes a comprehensive, automated test suite in [`test_suite.py`](file:///c:/Users/HP/OneDrive/Desktop/ai powered resume chatbot/Ai-Portfolio/Ai-Portfolio/test_suite.py):

```bash
cd Ai-Portfolio
python test_suite.py
```

### Coverage Overview (21 Unit Tests)
- **Groq LLM Engine**: Tests primary model invocation, automatic fallback to `llama-3.1-8b-instant`, in-memory 10-minute caching, mid-stream interruption protection, and token exhaustion recovery.
- **Multimodal Parser**: Tests DOCX paragraphs & tables parsing, image OCR extraction via Vision AI, and invalid format handling.
- **Role Fit Engine**: Tests dictionary parsing, list unrolling, wrapped JSON unwrapping, and multi-JD extraction.
- **FastAPI Endpoints**: Tests `/api/chat` non-streaming, `/api/chat/stream` token yielding, empty message handling, and upstream 503 error shielding.
- **Embeddings Validation**: Confirms 768-dimensional vector outputs matching the Qdrant Cloud schema.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).

