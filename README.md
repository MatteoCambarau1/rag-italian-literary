# Italian Literature RAG

A Retrieval-Augmented Generation (RAG) system that answers questions about Italian literary works. It retrieves relevant passages from a curated corpus of novels and uses Claude to generate grounded, contextual answers.

## Features

- Loads and indexes four Italian novels across two authors
- Splits texts into overlapping word-level chunks for precise retrieval
- Embeds chunks with a multilingual sentence transformer, enabling queries in any language
- Ranks chunks via cosine similarity — no vector database required
- Generates answers grounded exclusively in the retrieved passages using the Claude API

## Corpus

| Author | Work |
|---|---|
| Grazia Deledda | *Canne al vento* |
| Grazia Deledda | *Fior di Sardegna* |
| Luigi Pirandello | *Il fu Mattia Pascal* |
| Luigi Pirandello | *Sei personaggi in cerca d'autore* |

## Project Structure

```
RAG/
├── app.py                          # Main application entry point
├── corpora/
│   ├── deledda/
│   │   ├── canne_al_vento.txt
│   │   └── fior_di_sardegna.txt
│   └── pirandello/
│       ├── il_fu_mattia_pascal.txt
│       └── sei_personaggi_in_cerca_d_autore.txt
├── .env                            # API key (not tracked)
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.9 or higher
- An [Anthropic API key](https://console.anthropic.com/)

## Installation

**1. Clone the repository**

```bash
git clone <repository-url>
cd RAG
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install nltk sentence-transformers anthropic python-dotenv numpy
```

**4. Configure the API key**

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-key-here
```

## Usage

```bash
python app.py
```

The application will:
1. Load and chunk all novels
2. Build embeddings (this takes a moment on first run)
3. Prompt you to enter a question

**Example interaction**

```
Fai una domanda: Chi è Mattia Pascal e qual è il suo destino?

Risposta:
Mattia Pascal è il protagonista dell'omonimo romanzo di Pirandello...
```

You can ask questions in Italian or English — the multilingual model handles both.

## How It Works

The RAG pipeline follows four sequential stages:

**1. Ingestion**  
NLTK's `CategorizedPlaintextCorpusReader` loads `.txt` files from `corpora/`, organizing them by author subdirectory. Each document is tagged with its author and title.

**2. Chunking**  
Each novel is split into word-level chunks of 500 words with a 100-word overlap between consecutive chunks. Overlap ensures that passages spanning a chunk boundary are not lost during retrieval.

**3. Embedding and retrieval**  
All chunks are encoded into dense vectors using `paraphrase-multilingual-MiniLM-L12-v2` (via `sentence-transformers`). When a user submits a question, the question is encoded with the same model and cosine similarity is computed against every chunk embedding. The top 3 highest-scoring chunks are selected as context.

**4. Generation**  
The three retrieved chunks, labeled with their source title, are concatenated and sent to `claude-opus-4-6` via the Anthropic SDK. Claude is instructed to answer solely based on the provided passages, ensuring the response is grounded in the corpus.

## Configuration

The following parameters can be adjusted directly in `app.py`:

| Parameter | Default | Description |
|---|---|---|
| `chunk_size` | `500` | Number of words per chunk |
| `overlap` | `100` | Word overlap between consecutive chunks |
| `top_k` | `3` | Number of chunks retrieved per query |
| `model` | `claude-opus-4-6` | Claude model used for generation |
| `max_tokens` | `1024` | Maximum tokens in the generated response |

## Dependencies

| Package | Purpose |
|---|---|
| `nltk` | Corpus loading via `CategorizedPlaintextCorpusReader` |
| `sentence-transformers` | Multilingual text embeddings |
| `anthropic` | Claude API client |
| `python-dotenv` | `.env` file loading |
| `numpy` | Cosine similarity computation |

## License

This project is released for educational purposes. The literary texts included in the corpus are in the public domain.
