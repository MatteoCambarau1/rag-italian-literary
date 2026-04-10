import nltk
import numpy as np
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
from nltk.corpus import CategorizedPlaintextCorpusReader
from sentence_transformers import SentenceTransformer


def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
    return chunks

def cosine_similarity(a,b):
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))


if __name__ == "__main__":

    root_dir = './corpora'
    italian_authors_corpus = CategorizedPlaintextCorpusReader(
        './%s/' % root_dir,
        r'.*\.txt',
        cat_pattern=r'(\w+)/*',
        encoding='latin-1'
    )

    documents = []

    for author in italian_authors_corpus.categories():
        for fileid in italian_authors_corpus.fileids(categories=author):
            title = fileid.split('/')[1].replace('.txt', '')
            text = italian_authors_corpus.raw(fileids=fileid)
            documents.append({
                "text": text,
                "author": author,
                "title": title,
            })

    all_chunks = []

    for doc in documents:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "author": doc["author"],
                "title": doc["title"],
                "chunk_id": i,
            })

    print(f"Totale chunk: {len(all_chunks)}")

    print("Carico il modello di embedding...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    print("Creo gli embedding...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    print(f"Shape embeddings: {embeddings.shape}")

    query = input("Fai una domanda: ")
    query_vector = model.encode(query)

    scores = []
    for i, emb in enumerate(embeddings):
        score = cosine_similarity(query_vector, emb)
        scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)
    top_k = scores[:3]

    # Costruisci il contesto dai top 3 chunk
    contesto = ""
    for score, idx in top_k:
        contesto += f"[{all_chunks[idx]['title']}]\n{all_chunks[idx]['text']}\n\n"

    # Chiama Claude API
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    risposta = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"Basandoti solo sui seguenti brani:\n\n{contesto}\nRispondi a questa domanda: {query}"
            }
        ]
    )

    print("\nRisposta:")
    print(risposta.content[0].text)
