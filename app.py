import nltk
import numpy as np
import os
from dotenv import load_dotenv
import anthropic
from nltk.corpus import CategorizedPlaintextCorpusReader
from sentence_transformers import SentenceTransformer

load_dotenv()


class Document():
    def __init__(self, text, author, title):
        self.text = text
        self.author = author
        self.title = title


class Chunk():
    def __init__(self, text, author, title, chunk_id):
        self.text = text
        self.author = author
        self.title = title
        self.chunk_id = chunk_id


class Corpus():
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.documents = []
        self.all_chunks = []
        self.embeddings = None

    def load(self):
        nltk_corpus = CategorizedPlaintextCorpusReader(
            './%s/' % self.root_dir,
            r'.*\.txt',
            cat_pattern=r'(\w+)/*',
            encoding='latin-1'
        )
        for author in nltk_corpus.categories():
            for fileid in nltk_corpus.fileids(categories=author):
                title = fileid.split('/')[1].replace('.txt', '')
                text = nltk_corpus.raw(fileids=fileid)
                self.documents.append(Document(text, author, title))
        print(f"Documenti caricati: {len(self.documents)}")

    def build_chunks(self, chunk_size=500, overlap=100):
        for doc in self.documents:
            words = doc.text.split()
            step = chunk_size - overlap
            for i in range(0, len(words), step):
                chunk_words = words[i:i+chunk_size]
                chunk_text = " ".join(chunk_words)
                self.all_chunks.append(Chunk(chunk_text, doc.author, doc.title, i))
        print(f"Totale chunk: {len(self.all_chunks)}")

    def build_embeddings(self, model):
        texts = [c.text for c in self.all_chunks]
        self.embeddings = model.encode(texts, show_progress_bar=True)
        print(f"Shape embeddings: {self.embeddings.shape}")


class Rag():
    def __init__(self, corpus, model, anthropic_api_key):
        self.corpus = corpus
        self.model = model
        self.anthropic_api_key = anthropic_api_key

    def cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def ask(self, query):
        query_vector = self.model.encode(query)

        scores = []
        for i, emb in enumerate(self.corpus.embeddings):
            score = self.cosine_similarity(query_vector, emb)
            scores.append((score, i))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_k = scores[:3]

        contesto = ""
        for score, idx in top_k:
            contesto += f"[{self.corpus.all_chunks[idx].title}]\n{self.corpus.all_chunks[idx].text}\n\n"

        client = anthropic.Anthropic(api_key=self.anthropic_api_key)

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

        return risposta.content[0].text


if __name__ == "__main__":

    corpus = Corpus('./corpora')
    corpus.load()

    print("Carico il modello di embedding...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    corpus.build_chunks()
    corpus.build_embeddings(model)

    rag = Rag(corpus, model, os.getenv("ANTHROPIC_API_KEY"))

    query = input("Fai una domanda: ")
    print(rag.ask(query))
