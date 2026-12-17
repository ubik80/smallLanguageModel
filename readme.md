# Literary RAG-Transformer Chatbot

[![GitHub Stars](https://shields.io)](https://github.com)
![Python](https://shields.io)
![TensorFlow](https://shields.io)
![ChromaDB](https://shields.io)
![Gemini API](https://shields.io)

> [!TIP]
> **Fair play:** Cloning or using this repo? Be a good sport and leave a **⭐ St

An end-to-end **Retrieval-Augmented Generation (RAG) Encoder-Decoder Transformer** built from scratch in TensorFlow/Keras, trained on literary works to generate atmospheric, context-aware conversational responses.

Unlike projects that simply wrap an external LLM API, this repository implements the full ML lifecycle: PDF ingestion, custom subword vocabulary construction, vector-based context mining, synthetic Q/A data augmentation via structured LLM outputs, custom Transformer layers with weight tying, and a low-latency interactive CLI with Top-p sampling.

---

## Architecture & Pipeline Overview

```text
[ PDF Books ] ──► Step 0: Sentence Extraction & Cleaning (SQLite)
                       │
                       ├──► Step 1: Synthetic Q/A Generation (Gemini API + Pydantic)
                       │
                       ▼
                  Step 2: Subword Vocabulary Mapping (tiktoken p50k_base)
                       │
                       ▼
                  Step 3 & 4: Vector Indexing & Context Mining (ChromaDB)
                       │      (Retrieves Top-3 semantic matches while excluding
                       │       self & immediate successor to prevent data leakage)
                       ▼
                  Step 5: Custom Encoder-Decoder Transformer Training
                       │      Input : [Retrieved Context] <SEP> [Query / Sentence] <CLS>
                       │      Target: <SOS> [Next Sentence / Answer] <EOS>
                       ▼
                  Interactive Chat CLI (terminal.py)
                          (Live ChromaDB history query + Top-p Nucleus Sampling)
```

---

## Key Technical Highlights

* **Custom Transformer Architecture (`transformer_layers.py`):**
  * Built from scratch in TensorFlow/Keras using **Mixed Precision (`mixed_float16`)**.
  * 3 Encoder & 3 Decoder blocks (`EMBED_DIM=256`, `NUM_HEADS=8`, `FF_DIM=1024`) with Post-LayerNorm, GELU feed-forward networks, and causal attention masking.
  * **Weight Tying (`TiedOutputProjection`):** Shares weights between the token embedding layer and the final output projection matrix, reducing parameter count and improving generalization on compact corpora.
* **Leakage-Free RAG Context Mining (`step_3` & `step_4`):**
  * Embeds ~96,000 sentences into a local **ChromaDB** vector store.
  * Pre-computes semantic context snippets for training while explicitly filtering out the target sentence (`id + 1`) to avoid target leakage.
* **Synthetic Q/A Augmentation (`step_1_generate_qa.py`):**
  * Pure next-sentence prediction on novels teaches narrative continuation rather than direct question answering.
  * Uses the **Google Gemini API** with **Pydantic Structured Outputs** to generate stylistically consistent question-answer pairs across randomly sampled book passages, complete with rate-limit handling, exponential backoff retries, and resumable state tracking.
* **Optimized Inference Engine (`terminal.py`):**
  * Uses a compiled `@tf.function` graph with fixed tensor signatures for fast CPU/GPU generation (lightweight enough to run on a **Raspberry Pi 4/5**).
  * Implements **Top-p (Nucleus) Sampling**, temperature scaling, repetition penalty, special-token masking, and hot-reloading of model checkpoints during training (`/reload`).
  * Loads the vocabulary, sentence lookup, model, and Chroma collection when the chat starts, rather than as a side effect of importing the module. These resources are grouped in a `ChatRuntime`.
* **Import-safe pipeline steps and database sessions:**
  * Steps 0–4 perform their pipeline work only when their scripts are executed directly, so importing them does not delete data or rebuild indexes.
  * SQLAlchemy sessions in the pipeline, batch generator, and chat lookup use context managers and are closed when the operation finishes, including on errors.

---

## Project Structure

```text
├── run_pipeline.py                        # Orchestrates Steps 0–5 with cleanup & resume flags
├── step_0_create_corpus_books2sqlite.py   # Extracts & normalizes sentences from PDFs into SQLite
├── step_1_generate_qa.py                  # Generates synthetic Q/A pairs via Gemini API
├── step_2_create_corpus_sqlite2dicts.py   # Builds compact token-to-index vocabulary (corpus_dicts.pkl)
├── step_3_create_corpus_sqlite2chroma.py  # Indexes corpus sentences into ChromaDB
├── step_4_create_chroma_matches_db.py     # Mines Top-K semantic context matches per sentence
├── step_5_train_model.py                  # Trains the Transformer with AdamW & gradient clipping
├── terminal.py                            # Interactive CLI chat with live RAG & debug inspection
├── input_generator_db_10.py               # Balanced batch generator mixing narrative & Q/A pairs
├── transformer_layers.py                  # Custom Keras layers (PositionalEncoding, TiedOutputProjection, Blocks)
├── text_utils.py                          # Shared text normalization, regex splitting & tokenization
├── database_read_write.py                 # SQLAlchemy ORM models (Sentence, Context, QAPair)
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
Execute the full pipeline from scratch (cleans old artifacts and runs Steps 0 through 5):
```bash
python run_pipeline.py
```

Resume from a specific step (e.g., after generating a batch of Q/A pairs) or skip synthetic generation:
```bash
python run_pipeline.py 2          # Resume from Step 2 (Vocabulary -> ChromaDB -> Training)
python run_pipeline.py 0 --skip 1 # Run full pipeline without API calls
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

## Sample Output (Debug Mode)

```text
Du: Why do you spend so much time listening to jazz alone?
Bot: Music is the only thing that keeps the silence from swallowing the room whole.
```

---

## Disclaimer
Source book files (`books/`), generated databases, and API credentials (`private_constants.py`) are excluded from this repository via `.gitignore`.
