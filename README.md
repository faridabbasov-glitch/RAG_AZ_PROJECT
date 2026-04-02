# Azerbaijan AI Strategy RAG System (2025–2028)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector_DB-FAISS-00BFFF?style=flat)
![Groq](https://img.shields.io/badge/LLM-Llama_3.1_8B-F54E42?style=flat)


This project implements a Retrieval-Augmented Generation (RAG) pipeline that answers user questions strictly based on Azerbaijan's official AI Strategy document (Sections 1–7). The system minimizes hallucination by grounding every response in semantically retrieved, reranked context passages.

---

## System Pipeline
```
User Query
    │
    ▼
[Phase 1] Chunking       →  500 char chunks, 50 char overlap
    │
    ▼
[Phase 2] Embedding      →  FAISS vector store, Top-10 retrieval
    │
    ▼
[Phase 3] Reranking      →  Cross-Encoder scoring, Top-3 selected
    │
    ▼
[Phase 4] Generation     →  Llama 3.1 answers in Azerbaijani
```

---

## Tech Stack

| Component     | Technology                                      |
|---------------|-------------------------------------------------|
| LLM           | `llama-3.1-8b-instant` (Groq API)              |
| Embeddings    | `paraphrase-multilingual-MiniLM-L12-v2`         |
| Vector DB     | `FAISS IndexFlatIP`                             |
| Reranker      | `cross-encoder/ms-marco-MiniLM-L-6-v2`          |
| Language      | Python 3.10+                                    |

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/faridabbasov-glitch/RAG_AZ_PROJECT.git
cd RAG_AZ_PROJECT
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```


### 3. Configure environment variables
Create a `.env` file in the project root:
```bash
# Windows (PowerShell)
New-Item .env -ItemType File

# Linux / macOS
touch .env
```

Then open it and add your API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```


### 4. Run
```bash
python main.py
```
```

---
```

## Usage
```
Sual: Strategiyanın əsas məqsədləri nədir?

Cavab: Strategiyanın əsas məqsədləri arasında süni intellekt sənayesinin
inkişafı, ixtisaslı kadr potensialının gücləndirilməsi, dövlət idarəçiliyində
süni intellektin tətbiqi və regional süni intellekt mərkəzlərinin yaradılması
yer alır...

# Çıxış üçün:
exit
```

---

## Phase Details

**Phase 1 - Chunking**
- Chunk size: ~500 characters
- Overlap: ~50 characters (8 words) between chunks
- Each chunk tagged with source section name

**Phase 2 - Embedding & Retrieval**
- `paraphrase-multilingual-MiniLM-L12-v2` chosen for Azerbaijani language support
- L2-normalized vectors stored in FAISS for cosine similarity search
- Top-10 candidates retrieved per query

**Phase 3 - Reranking**
- Cross-Encoder jointly processes `(query, chunk)` pairs
- More accurate than bi-encoder scoring alone
- Top-3 chunks selected as final context

**Phase 4 - Generation**
- System prompt enforces context-only, Azerbaijani-language answers
- `temperature=0.1` for factual, deterministic output

---

## Project Structure
```
RAG_AZ_PROJECT/
├── main.py            
├── .env               
├── requirements.txt   
└── README.md          
```

---

## Source Document

> **"Azərbaycan Respublikasının 2025–2028-ci illər üçün süni intellekt Strategiyası"**  
> Presidential Decree No. 530 — March 19, 2025  
> Sections covered: `Overview` · `Global Trends` · `Current State` · `Target Indicators` · `Objectives` · `Priority Directions` · `Financing`
