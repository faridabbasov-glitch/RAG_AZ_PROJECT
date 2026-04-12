import os
from dotenv import load_dotenv
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import Groq
load_dotenv()


with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SECTION_MARKERS = [
    ("AZƏRBAYCAN RESPUBLİKASI PREZİDENTİNİN SƏRƏNCAMI", "decree",    "Sərəncam"),
    ("1. Qısa xülasə",                                   "section_1", "Qısa xülasə"),
    ("2. Qlobal trendlər",                               "section_2", "Qlobal trendlər"),
    ("3. Mövcud vəziyyətin təhlili",                     "section_3", "Mövcud vəziyyət"),
    ("4. Hədəf göstəriciləri",                           "section_4", "Hədəf göstəriciləri"),
    ("5. Strategiyanın məqsədləri",                      "section_5", "Strategiyanın məqsədləri"),
    ("6. Strategiyanın prioritet istiqamətləri",         "section_6", "Prioritet istiqamətlər"),
    ("7. Maliyyələşdirmə mexanizmləri",                  "section_7", "Maliyyələşdirmə"),
]

def build_section_index(text):
    index = []
    for marker, sec_id, sec_name in SECTION_MARKERS:
        pos = text.find(marker)
        if pos != -1:
            index.append((pos, sec_id, sec_name))
    index.sort(key=lambda x: x[0])
    return index

def find_section_by_charpos(char_pos, section_index):
    current_id, current_name = "decree", "Sərəncam"
    for pos, sec_id, sec_name in section_index:
        if pos <= char_pos:
            current_id, current_name = sec_id, sec_name
        else:
            break
    return current_id, current_name

def chunk_text_with_metadata(text, chunk_size=500, overlap_words=8):
    section_index = build_section_index(text)
    words = text.split()
    chunks = []
    
    word_char_positions = []
    current_pos = 0
    for word in words:
        while current_pos < len(text) and text[current_pos] == ' ':
            current_pos += 1
        word_char_positions.append(current_pos)
        current_pos += len(word)

    start_idx = 0
    while start_idx < len(words):
        current_words = []
        current_len = 0
        idx = start_idx
        while idx < len(words) and current_len + len(words[idx]) + 1 <= chunk_size:
            current_words.append(words[idx])
            current_len += len(words[idx]) + 1
            idx += 1
        
        if not current_words:
            start_idx += 1
            continue

        chunk_text = " ".join(current_words).strip()
        char_start = word_char_positions[start_idx]
        char_end = char_start + len(chunk_text)
        char_mid = (char_start + char_end) // 2
        sec_id, sec_name = find_section_by_charpos(char_mid, section_index)

        chunks.append({
            "chunk_id": len(chunks),
            "text": chunk_text,
            "metadata": {
                "section_id": sec_id,
                "section_name": sec_name,
                "source": "AZ_AI_Strategy_2025_2028"
            }
        })
        start_idx = max(start_idx + 1, idx - overlap_words)
    return chunks


chunks = chunk_text_with_metadata(text)
texts = [c["text"] for c in chunks]
embeddings = embed_model.encode(texts, convert_to_numpy=True).astype("float32")
faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]
faiss_index = faiss.IndexFlatIP(dimension)
faiss_index.add(embeddings)

system_prompt = """Siz Azərbaycan Respublikasının AI Strategiyası (2025-2028) sənədini təhlil edən ekspertsiniz.
Əgər istifadəçi adi söhbət edirsə (salam, necəsən və s.), təbii cavab verin.
Suala YALNIZ təqdim olunan kontekst əsasında cavab verin. 
Kontekstdə olmayan heç bir məlumatı əlavə etməyin. Cavabı Azərbaycan dilində yazın."""


print("Sistem hazırdır. Sualınızı verə bilərsiniz (Çıxış üçün 'exit' yazın).")

while True:
    query = input("\nSual: ")
    if query.lower() == "exit":
        break

    
    query_vec = embed_model.encode([query]).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = faiss_index.search(query_vec, 10)

    
    top10_chunks = [chunks[idx] for idx in indices[0]]
    rerank_pairs = [(query, c["text"]) for c in top10_chunks]
    rerank_scores = reranker.predict(rerank_pairs)
    
    indexed_reranked = sorted(list(enumerate(rerank_scores)), key=lambda x: x[1], reverse=True)
    top3_indices = [i for i, score in indexed_reranked[:3]]
    top3_chunks = [top10_chunks[i] for i in top3_indices]

    
    context = "\n\n---\n\n".join([f"[Bölmə: {c['metadata']['section_name']}]\n{c['text']}" for c in top3_chunks])
    user_prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nAnswer strictly based on the context in Azerbaijani."

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1
    )

    print("\nCavab:")
    print(response.choices[0].message.content)
