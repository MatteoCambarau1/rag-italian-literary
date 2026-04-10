"""
chunker.py
Divide un testo lungo in chunk (pezzi) di dimensione controllata, con overlap.

Concetto chiave - overlap:
    Senza overlap:  [chunk1][chunk2][chunk3]
    Con overlap:    [chunk1    ]
                         [chunk2    ]
                              [chunk3    ]

    L'overlap evita di perdere contesto ai confini tra un chunk e l'altro.
    Es: se una frase importante è a cavallo tra chunk1 e chunk2, l'overlap
    garantisce che appaia intera almeno in uno dei due chunk.
"""


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """
    Divide il testo in chunk di ~chunk_size parole con overlap parole di sovrapposizione.

    Strategia:
        1. Tokenizza per parole (split su spazi)
        2. Avanza di (chunk_size - overlap) parole ad ogni passo
        3. Ogni chunk è la giunzione delle parole in quell'intervallo

    Parametri:
        text       : il testo da dividere
        chunk_size : dimensione del chunk in parole (default 500)
        overlap    : numero di parole condivise tra chunk consecutivi (default 50)

    Ritorna:
        Lista di stringhe, ognuna è un chunk di testo.
    """
    # Tokenizzazione semplice: split sugli spazi
    # (già sai cos'è la tokenizzazione — qui usiamo quella più basilare)
    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap  # quante parole avanziamo ad ogni passo
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        start += step

    return chunks


def chunk_documents(documents: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Applica chunk_text a ogni documento e mantiene i metadati.

    Ritorna una lista di chunk, ognuno con:
        - "text"   : il testo del chunk
        - "author" : autore del documento di origine
        - "title"  : titolo del documento di origine
        - "chunk_id": indice del chunk all'interno del documento
    """
    all_chunks = []

    for doc in documents:
        chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "author": doc["author"],
                "title": doc["title"],
                "chunk_id": i,
            })

        print(f"  {doc['author']}/{doc['title']}: {len(chunks)} chunk")

    return all_chunks


if __name__ == "__main__":
    from loader import load_corpora

    print("Caricamento documenti...")
    docs = load_corpora("corpora")

    print("\nChunking...")
    chunks = chunk_documents(docs, chunk_size=500, overlap=50)

    print(f"\nTotale chunk: {len(chunks)}")
    print("\n--- Esempio: primo chunk di canne_al_vento ---")
    for c in chunks:
        if c["title"] == "canne_al_vento":
            print(c["text"][:300])
            print(f"\n[autore: {c['author']}, chunk #{c['chunk_id']}]")
            break
