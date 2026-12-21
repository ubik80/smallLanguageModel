# --- Verzeichnisse & Dateipfade ---
BOOKS_DIR = "books/"
DB_DIR = "db"
CHROMA_PATH = "chroma"
DICTS_PATH = "corpus_dicts.pkl"
MODEL_PATH = "model.keras"
STATE_PATH = "train_state_tied.json"

# --- Datenbank- & Collection-Namen ---
CORPUS_DB_NAME = "book_corpus"
QA_DB_NAME = "qa_pairs_corpus"  # Erzeugt automatisch db/qa_pairs_corpus.db
MATCHES_DB_NAME = "chroma_matches"
CHROMA_COLLECTION_NAME = "sentences"

# --- Tokenizer & Textverarbeitung ---
BPE_ENCODING_NAME = "p50k_base"
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<SOS>", "<EOS>", "<SEP>"]
MIN_SENTENCE_LENGTH = 16

# --- Synthetische QA-Generierung (Gemini) ---
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
QA_CHUNK_SIZE = 10
QA_PAIRS_PER_CHUNK = 5
QA_REQUEST_DELAY_SEC = 4.2
QA_SAMPLE_RATIO = 0.2
MAX_QA_PAIRS_PER_RUN = 50000  # Hartes Limit pro Durchlauf (None = unbegrenzt)

# --- Retrieval / Kontext-Mining ---
TOP_K_CONTEXT = 3
CHROMA_CANDIDATE_RESULTS = 10

# --- Modell-Architektur (RTX 4070 Sweet-Spot) ---
MAX_ENC_LEN = 384
MAX_DEC_LEN = 128
EMBED_DIM = 512
NUM_HEADS = 8
FF_DIM = 2048
NUM_LAYERS = 4
DROPOUT = 0.22

# --- Training ---
BATCH_SIZE = 32
STEPS_PER_EPOCH = 500
EPOCHS = 1000
LEARNING_RATE = 1e-5 #3e-4 #1e-4 #1e-5
WEIGHT_DECAY = 0.01
CLIPNORM = 1.0
IGNORE_CLASS_ID = -100

# --- Inferenz / Sampling ---
DEFAULT_TEMPERATURE = 0.55
DEFAULT_TOP_P = 0.85
DEFAULT_REPETITION_PENALTY = 1.25
MAX_HISTORY_TURNS = 2
