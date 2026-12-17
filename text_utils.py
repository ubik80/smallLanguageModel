import pickle
import re

import tiktoken

from constants import BPE_ENCODING_NAME, DICTS_PATH, MIN_SENTENCE_LENGTH

SENTENCE_PATTERN = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?<!\betc)(?<!\bz\.B)(?<!\bd\.h)(?<!\bNr)(?<!\d)[^.!?]+[.!?]+(?=\s|$)"
)

_BPE_ENCODING = None


def get_bpe():
    global _BPE_ENCODING
    if _BPE_ENCODING is None:
        _BPE_ENCODING = tiktoken.get_encoding(BPE_ENCODING_NAME)
    return _BPE_ENCODING


def load_vocab(dicts_path: str = DICTS_PATH) -> tuple[dict, dict, int]:
    """Lädt das gespeicherte Vokabular (tkn_to_idx, idx_to_tkn, vocab_size)."""
    with open(dicts_path, "rb") as vocab_file:
        dicts = pickle.load(vocab_file)
    return dicts["tkn_to_idx"], dicts["idx_to_tkn"], dicts["vocab_size"]


def normalize_text(text: str) -> str:
    """Vereinheitlicht Whitespace und typografische Anführungszeichen."""
    if not text:
        return ""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return text.strip()


def clean_book_text(raw_text: str) -> str:
    """Bereinigt extrahierten PDF-Text inklusive Silbentrennung am Zeilenende."""
    if not raw_text:
        return ""
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw_text)
    text = text.replace('" "', " ")
    return normalize_text(text)


def split_into_sentences(text: str, min_length: int = MIN_SENTENCE_LENGTH) -> list[str]:
    """Zerlegt bereinigten Text in einzelne Sätze mit abschließendem Leerzeichen."""
    matches = SENTENCE_PATTERN.findall(text)
    return [m.strip() + " " for m in matches if len(m.strip()) >= min_length]


def encode_text(text: str, tkn_to_idx: dict, unk_id: int) -> list[int]:
    """Wandelt Rohtext per tiktoken in Modell-Vokabular-IDs um."""
    if not text:
        return []
    tokenizer_ids = get_bpe().encode(text)
    return [tkn_to_idx.get(tokenizer_id, unk_id) for tokenizer_id in tokenizer_ids]


def decode_tokens(model_ids: list[int], idx_to_tkn: dict) -> str:
    """Wandelt generierte Modell-Token-IDs wieder in lesbaren Text um."""
    tokenizer_ids = [
        idx_to_tkn[mid] for mid in model_ids if isinstance(idx_to_tkn.get(mid), int)
    ]
    return get_bpe().decode(tokenizer_ids).strip()


def build_encoder_sequence(
    current_text: str,
    context_text: str,
    tkn_to_idx: dict,
    max_enc_len: int,
) -> list[int]:
    """Erstellt die einheitliche Encoder-Sequenz: [Kontext] + <SEP> + [Input] + <CLS>."""
    unk_id = tkn_to_idx["<UNK>"]
    sep_id = tkn_to_idx["<SEP>"]
    cls_id = tkn_to_idx["<CLS>"]

    curr_tokens = encode_text(current_text, tkn_to_idx, unk_id)[: max_enc_len // 2]

    context_tokens = []
    if context_text:
        max_ctx_len = max_enc_len - len(curr_tokens) - 2
        c_tokens = encode_text(context_text, tkn_to_idx, unk_id)[:max_ctx_len]
        context_tokens = c_tokens + [sep_id]

    return (context_tokens + curr_tokens)[: max_enc_len - 1] + [cls_id]
