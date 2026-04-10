"""
loader.py
Carica i file .txt dalla cartella corpora e restituisce una lista di documenti.
Ogni documento è un dizionario con il testo e i metadati (autore, titolo).
"""

import os


def load_corpora(corpora_dir: str) -> list[dict]:
    """
    Scorre ricorsivamente corpora_dir e carica tutti i file .txt.

    Struttura attesa:
        corpora/
            deledda/
                canne_al_vento.txt
            pirandello/
                il_fu_mattia_pascal.txt

    Ritorna una lista di dizionari:
        [
            {
                "text": "...",
                "author": "deledda",
                "title": "canne_al_vento",
                "filepath": "corpora/deledda/canne_al_vento.txt"
            },
            ...
        ]
    """
    documents = []

    for author in os.listdir(corpora_dir):
        author_path = os.path.join(corpora_dir, author)

        # Salta se non è una cartella (es. .DS_Store)
        if not os.path.isdir(author_path):
            continue

        for filename in os.listdir(author_path):
            if not filename.endswith(".txt"):
                continue

            filepath = os.path.join(author_path, filename)
            title = filename.replace(".txt", "")

            # I file sono in latin-1 (encoding tipico dei testi Liberliber)
            with open(filepath, encoding="latin-1") as f:
                text = f.read()

            documents.append({
                "text": text,
                "author": author,
                "title": title,
                "filepath": filepath,
            })

            print(f"  Caricato: {author}/{filename} ({len(text):,} caratteri)")

    return documents


if __name__ == "__main__":
    # Test rapido: esegui questo file direttamente per verificare il caricamento
    docs = load_corpora("corpora")
    print(f"\nTotale documenti caricati: {len(docs)}")
    for doc in docs:
        print(f"  - {doc['author']}/{doc['title']}: {len(doc['text']):,} caratteri")
