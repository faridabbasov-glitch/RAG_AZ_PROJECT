# 🇦🇿 Azerbaijan AI Strategy RAG System (2025–2028)

> **Advanced RAG Pipeline with Reranking** — built on the official *"Azerbaijan Republic National Strategy for Artificial Intelligence 2025–2028"* document.

---

## Project Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline that answers user questions strictly based on Azerbaijan's official AI Strategy document (Sections 1–7). The system minimizes hallucination by grounding every response in semantically retrieved, reranked context passages.

---

## System Architecture

The pipeline consists of four sequential phases:

```
User Query
    │
    ▼
[Phase 1] Data Ingestion & Chunking
    │  - Extract text (Sections 1–7)
    │  - Split into ~500-char chunks with ~50-char overlap
    ▼
[Phase 2] Vector Store & Embedding
    │  - Encode chunks with multilingual SentenceTransformer
    │  - Store in FAISS index (cosine similarity via L2 normalization)
    │  - Retrieve Top-10 candidates for any query
    ▼
[Phase 3] Reranking (Cross-Encoder)
    │  - Re-score each (query, chunk) pair with a Cross-Encoder
    │  - Select Top-3 highest-scored chunks as final context
    ▼
[Phase 4] LLM Generation (Groq / Llama)
       - System prompt enforces context-only, Azerbaijani-language answers
       - Returns grounded, factual response
```

---

## Project Structure

```
RAG_AZ_PROJECT/
├── main.py              # Entry point — full pipeline
├── .env                 # API key (not committed)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Tech Stack

| Component        | Technology                                          |
|-----------------|-----------------------------------------------------|
| **LLM**          | `llama-3.1-8b-instant` via Groq API                |
| **Embeddings**   | `paraphrase-multilingual-MiniLM-L12-v2` (SentenceTransformers) |
| **Vector DB**    | FAISS (`IndexFlatIP` with L2 normalization)         |
| **Reranker**     | `cross-encoder/ms-marco-MiniLM-L-6-v2`             |
| **Language**     | Python 3.10+                                        |

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/faridabbasov-glitch/RAG_AZ_PROJECT.git
cd RAG_AZ_PROJECT
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> Get a free API key at [console.groq.com](https://console.groq.com)

### 4. Run the system

```bash
python main.py
```

---

## Usage

Once running, type your question at the prompt:

```
Sual: Strategiyanın əsas məqsədləri nədir?
```

The system will retrieve relevant passages from the document and return an answer in Azerbaijani.

To exit:

```
exit
```

---

## Pipeline Deep Dive

### Phase 1 — Data Ingestion & Chunking

The official document text (Sections 1–7 of the AI Strategy) is split into overlapping chunks:

- **Chunk size:** ~500 characters  
- **Overlap:** ~50 characters (8 words) between consecutive chunks  
- **Metadata:** Each chunk is tagged with its source section (e.g., *"Strategiyanın məqsədləri"*, *"Qlobal trendlər"*) using position-based section detection

This overlap prevents context from being lost at chunk boundaries.

### Phase 2 — Vector Store & Embedding

Each chunk is encoded using **`paraphrase-multilingual-MiniLM-L12-v2`**, a model specifically chosen for its strong multilingual support including Azerbaijani.

- Embeddings are L2-normalized before insertion into a **FAISS `IndexFlatIP`** index, enabling cosine similarity search.
- At query time, the top **10 most similar chunks** are retrieved as candidates.

### Phase 3 — Reranking

The 10 retrieved candidates are re-evaluated using a **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`). Unlike bi-encoders, a Cross-Encoder jointly processes the query and each chunk together, producing a much more accurate relevance score.

- Each `(query, chunk)` pair receives a rerank score.
- Only the **top 3 chunks** are passed to the LLM, reducing noise and token usage.

### Phase 4 — LLM Generation

The 3 reranked context chunks are assembled into a structured prompt:

```
[System]: Answer strictly from the provided context in Azerbaijani.
[User]:   CONTEXT: <top 3 chunks>
          QUESTION: <user query>
```

The LLM (`llama-3.1-8b-instant`) generates a concise, factual answer at `temperature=0.1` to minimize creative deviation.

---

## 🧪 Example Query

**Input:**
```
Sual: AI sahəsində kadr hazırlığı üçün hansı tədbirlər nəzərdə tutulub?
```

**Output (example):**
```
Süni intellekt və məlumat idarəetməsi üzrə kadr potensialının gücləndirilməsi 
məqsədilə dövlət orqanlarının rəhbər heyəti üçün xüsusi təlimlər keçirilməsi, 
Süni İntellekt Akademiyasının yaradılması və nüfuzlu xarici təhsil müəssisələri 
ilə əməkdaşlığın genişləndirilməsi nəzərdə tutulur...
```

---

## Key Design Decisions

| Decision | Rationale |
|---------|-----------|
| Multilingual embedding model | Azerbaijani is a low-resource language; `paraphrase-multilingual-MiniLM-L12-v2` handles it reliably |
| FAISS over ChromaDB | Lightweight, no server setup required, fast for single-document scale |
| Cross-Encoder reranking | Bi-encoder retrieval optimizes for speed; Cross-Encoder reranking corrects relevance ranking at higher cost — best of both worlds |
| Top-3 context window | Balances context richness vs. LLM noise/distraction |
| `temperature=0.1` | Low temperature keeps answers factual and deterministic |
| Section-aware metadata | Helps trace which part of the strategy each answer comes from |

---

## Requirements

```
sentence-transformers
faiss-cpu
groq
python-dotenv
numpy
```

---

## Source Document

**"Azərbaycan Respublikasının 2025–2028-ci illər üçün süni intellekt Strategiyası"**  
Approved by Presidential Decree No. 530, dated March 19, 2025.  
Sections covered: 1 (Overview) · 2 (Global Trends) · 3 (Current State) · 4 (Target Indicators) · 5 (Objectives) · 6 (Priority Directions) · 7 (Financing Mechanisms)

---

## Author

**Farid Abbasov**  
[github.com/faridabbasov-glitch](https://github.com/faridabbasov-glitch)
