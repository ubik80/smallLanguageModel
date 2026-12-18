# Literary RAG-Transformer Chatbot

> [!TIP]
> **Fair play:** Cloning or using this repo? Be a good sport and leave a **⭐ Star** on your way out — it keeps open-source karma balanced!


An end-to-end **Retrieval-Augmented Generation (RAG) Encoder-Decoder Transformer** built from scratch in TensorFlow/Keras, trained on literary works to generate atmospheric, context-aware conversational responses.

Unlike projects that simply wrap an external LLM API, this repository implements the full ML lifecycle: PDF ingestion, custom subword vocabulary construction, incremental vector-based context mining, synthetic Q/A data augmentation via structured LLM outputs, custom Transformer layers with weight tying, and a low-latency interactive CLI with Top-p sampling.

---

## Architecture & Pipeline Overview

```text
[ PDF Books ] ──► Step 0: Incremental PDF Ingestion & Sentence Cleaning (SQLite + SHA-256)
                       │
                       ├──► Step 1: Synthetic Q/A Generation (Gemini API + Pydantic)
                       │
                       ▼
                  Step 2: Subword Vocabulary Mapping (tiktoken p50k_base, frozen once trained)
                       │
                       ▼
                  Step 3 & 4: Incremental Vector Indexing & Context Mining (ChromaDB)
                       │      (Retrieves Top-3 cosine matches per book while excluding
                       │       self & immediate successor to prevent data leakage)
                       ▼
                  Step 5: Custom Encoder-Decoder Transformer Training
                       │      Input : [Retrieved Context] <SEP> [Query / Sentence]
                       │      Target: <SOS> [Next Sentence / Answer] <EOS>
                       ▼
                  Interactive Chat CLI (terminal.py)
                          (Live ChromaDB history query + Top-p Nucleus Sampling)
```

---

## Key Technical Highlights

* **Custom Transformer Architecture (`transformer_layers.py` & `step_5_train_model.py`):**
  * Built from scratch in TensorFlow/Keras using **Mixed Precision (`mixed_float16`)** with a `LossScaleOptimizer` wrapper around `AdamW` (`weight_decay=1e-4`, `global_clipnorm=1.0`) and cosine-decayed warmup learning rate (`MAX_LR=5e-4`).
  * 3 Encoder & 3 Decoder blocks (`EMBED_DIM=256`, `NUM_HEADS=4`, `FF_DIM=1024`, `DROPOUT=0.2`, `MAX_ENC_LEN=256`, `MAX_DEC_LEN=128`) with GELU feed-forward networks and causal attention masking.
  * **Weight Tying (`TiedOutputProjection`):** Shares weights between the token embedding layer and the final output projection matrix, reducing parameter count and improving generalization on compact corpora.
* **Leakage-Free Incremental RAG Context Mining (`step_3` & `step_4`):**
  * Incrementally embeds new corpus sentences into a local **ChromaDB** vector store (`cosine` space) with `book_id` metadata using batch upserts, skipping already indexed sentences.
  * Incrementally computes Top-3 (`TOP_K=3`) semantic context snippets per book (`book_id`) for newly added sentences while explicitly filtering out the query sentence (`id`) and the target sentence (`id + 1`) to avoid target leakage.
* **Synthetic Q/A Augmentation & Balanced Batching (`step_1_generate_qa.py` & `input_generator_db_10.py`):**
  * Pure next-sentence prediction on novels teaches narrative continuation rather than direct question answering; the batch generator (`input_generator_db_10.py`) therefore mixes **80% narrative continuations** with **20% synthetic Q/A pairs** (`QA_SAMPLE_RATIO=0.2`).
  * Uses the **Google Gemini API** (`gemini-2.5-flash-lite`) with **Pydantic Structured Outputs** to generate stylistically consistent question-answer pairs across randomly sampled book passages, complete with SHA-256 deduplication, rate-limit handling, exponential backoff retries, and resumable state tracking.
* **Optimized Inference Engine (`terminal.py`):**
  * Uses a compiled `@tf.function` graph with fixed tensor signatures for fast CPU/GPU generation (lightweight enough to run on a **Raspberry Pi 4/5**).
  * Implements **Top-p (Nucleus) Sampling**, temperature scaling, repetition penalty, special-token masking, and hot-reloading of model checkpoints during training (`/reload`).
  * Loads the vocabulary, sentence lookup, model, and Chroma collection when the chat starts, rather than as a side effect of importing the module. These resources are grouped in a `ChatRuntime`.
* **Incremental & Import-Safe Pipeline:**
  * **SHA-256 Book Tracking (`step_0`):** Already ingested PDFs are tracked in SQLite (`Book` table) and skipped on subsequent runs unless `--reset` is passed.
  * **Incremental Vector & Match Updates (`step_3` & `step_4`):** Existing Chroma embeddings and `chroma_matches.db` entries are preserved across runs; only newly added books/sentences are embedded and matched.
  * **Vocabulary & Checkpoint Persistence (`step_2` & `step_5`):** Freezes `corpus_dicts.pkl` once a `model.keras` checkpoint exists to preserve embedding indices across incremental book additions, and automatically resumes training via `train_state_tied.json`.
  * **Import Safety & Clean Sessions:** Steps 0–5 execute pipeline logic only inside `if __name__ == "__main__":`, and SQLAlchemy sessions across the pipeline, batch generator, and chat lookup use context managers (`with get_session()`) to guarantee cleanup.

---

## Project Structure

```text
├── run_pipeline.py                        # Orchestrates Steps 0–5 with incremental, skip & --reset flags
├── step_0_create_corpus_books2sqlite.py   # Extracts & normalizes sentences from new PDFs into SQLite
├── step_1_generate_qa.py                  # Generates synthetic Q/A pairs via Gemini API
├── step_2_create_corpus_sqlite2dicts.py   # Builds & freezes token-to-index vocabulary (corpus_dicts.pkl)
├── step_3_create_corpus_sqlite2chroma.py  # Incrementally indexes new corpus sentences into ChromaDB
├── step_4_create_chroma_matches_db.py     # Incrementally mines Top-K context matches per sentence & book
├── step_5_train_model.py                  # Trains & resumes the Transformer with AdamW & cosine warmup
├── terminal.py                            # Interactive CLI chat with live RAG & debug inspection
├── input_generator_db_10.py               # Balanced batch generator mixing 80% narrative & 20% Q/A pairs
├── transformer_layers.py                  # Custom Keras layers (PositionalEncoding, TiedOutputProjection, Blocks)
├── text_utils.py                          # Shared text normalization, regex splitting & tokenization
├── database_read_write.py                 # SQLAlchemy ORM models (Book, Sentence, Context, QAPair)
├── constants.py                           # Central configuration for paths, model & hyperparameters
├── pyproject.toml                         # Ruff formatting and lint configuration
├── requirements-dev.txt                   # Development tools (Ruff)
└── private_constants.py                   # Local API key storage (excluded via .gitignore)
```

---

## Quickstart

### 1. Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For consistent formatting and lint checks, install the development tool and run:
```bash
pip install -r requirements-dev.txt
python -m ruff format .
python -m ruff check .
```
Ruff's formatting and lint rules are configured in `pyproject.toml`.

### 2. Configuration
1. Place your source `.pdf` files inside the `books/` directory.
2. Create a `private_constants.py` file in the project root with your Gemini API key:
   ```python
   GEMINI_API_KEY = "your_api_key_here"
   ```

### 3. Run the Training Pipeline
Run the pipeline incrementally (ingests newly added PDFs, incrementally updates ChromaDB/matches, and continues training without deleting existing databases, vocabulary, or checkpoints):
```bash
python run_pipeline.py
```

Perform a reset of corpus, ChromaDB, matches, vocabulary, and model checkpoints before running Steps 0–5 from scratch (preserves `qa_pairs_corpus.db` to save API time):
```bash
python run_pipeline.py 0 --reset
```

Resume from a specific step or skip steps (comma-separated):
```bash
python run_pipeline.py 2            # Resume from Step 2 (Vocabulary -> ChromaDB -> Training)
python run_pipeline.py 0 --skip 1   # Run full pipeline without Gemini API calls
python run_pipeline.py 2 --skip 3,4 # Rebuild matches/training while skipping Chroma indexing
```

### 4. Start the Interactive Chat
```bash
python terminal.py
```

**Available CLI Commands:**
* `/debug` – Inspect live ChromaDB retrieval hits, cosine distances, token counts, and `<UNK>` ratio.
* `/reload` – Hot-reload the latest `model.keras` checkpoint while training continues in another terminal.
* `/reset` – Clear the conversation memory buffer.
* `exit` – Quit the session.

---

## Disclaimer
Source book files (`books/`), generated databases, and API credentials (`private_constants.py`) are excluded from this repository via `.gitignore`.
