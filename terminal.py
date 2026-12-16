import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow import keras
import chromadb
from constants import (
    CHROMA_CANDIDATE_RESULTS,
    CHROMA_COLLECTION_NAME,
    CHROMA_PATH,
    CORPUS_DB_NAME,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_DEC_LEN,
    MAX_ENC_LEN,
    MAX_HISTORY_TURNS,
    MODEL_PATH,
    STATE_PATH,
    TOP_K_CONTEXT,
)
from database_read_write import Sentence, get_sqlite_session
from transformer_layers import CUSTOM_OBJECTS
from text_utils import (
    build_encoder_sequence,
    decode_tokens,
    encode_text,
    load_vocab,
    normalize_text,
)

tkn_to_idx, idx_to_tkn, _ = load_vocab()

pad_id = tkn_to_idx["<PAD>"]
cls_id = tkn_to_idx["<CLS>"]
unk_id = tkn_to_idx["<UNK>"]
sos_id = tkn_to_idx["<SOS>"]
eos_id = tkn_to_idx["<EOS>"]
sep_id = tkn_to_idx["<SEP>"]

SPECIAL_BLOCK_IDS = np.array([pad_id, cls_id, unk_id, sos_id, sep_id], dtype=np.int32)
HISTORY_REPEAT_PENALTY = 1.15
MIN_RETRIEVED_CHARS = 35


def load_sentence_lookup() -> dict[int, tuple[int, str]]:
    """Lädt alle Buchsätze in den RAM für schnellen Nachbarsatz-Lookup (sid-1, sid, sid+1)."""
    session = get_sqlite_session(CORPUS_DB_NAME)
    rows = session.query(Sentence.id, Sentence.book_id, Sentence.sentence).all()
    session.close()
    return {sid: (book_id, text.strip()) for sid, book_id, text in rows if text}


SENTENCE_LOOKUP = load_sentence_lookup()


def expand_with_neighbors(sid: int, fallback_doc: str) -> str:
    """Erweitert einen Treffersatz um seinen direkten Vorgänger- und Nachfolgersatz im selben Buch."""
    entry = SENTENCE_LOOKUP.get(sid)
    if not entry:
        return fallback_doc.strip()

    book_id, center_text = entry
    parts = []

    prev_entry = SENTENCE_LOOKUP.get(sid - 1)
    if prev_entry and prev_entry[0] == book_id:
        parts.append(prev_entry[1])

    parts.append(center_text)

    next_entry = SENTENCE_LOOKUP.get(sid + 1)
    if next_entry and next_entry[0] == book_id:
        parts.append(next_entry[1])

    return " ".join(parts)


def get_current_epoch():
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("completed_epochs", "?")
        except Exception:
            pass
    return "?"


def build_inference_fn():
    loaded_model = keras.models.load_model(
        MODEL_PATH, custom_objects=CUSTOM_OBJECTS, compile=False
    )

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, MAX_ENC_LEN], dtype=tf.int32),
            tf.TensorSpec(shape=[1, MAX_DEC_LEN], dtype=tf.int32),
        ],
        jit_compile=False,
    )
    def fast_forward(enc_in, dec_in):
        return loaded_model([enc_in, dec_in], training=False)

    _dummy_enc = tf.fill([1, MAX_ENC_LEN], tf.constant(pad_id, dtype=tf.int32))
    _dummy_dec = tf.fill([1, MAX_DEC_LEN], tf.constant(pad_id, dtype=tf.int32))
    _ = fast_forward(_dummy_enc, _dummy_dec)
    return fast_forward


fast_forward = build_inference_fn()

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_collection(CHROMA_COLLECTION_NAME)


def apply_penalty(logits: np.ndarray, token_ids, penalty: float):
    if not token_ids or penalty == 1.0:
        return
    unique_ids = np.fromiter(set(token_ids), dtype=np.int32)
    pos_mask = logits[unique_ids] > 0
    logits[unique_ids[pos_mask]] /= penalty
    logits[unique_ids[~pos_mask]] *= penalty


def sample_top_p(
    logits,
    generated_ids,
    recent_bot_ids=None,
    temperature=DEFAULT_TEMPERATURE,
    top_p=DEFAULT_TOP_P,
    repetition_penalty=DEFAULT_REPETITION_PENALTY,
):
    logits = np.array(logits, dtype=np.float64)

    apply_penalty(logits, recent_bot_ids, HISTORY_REPEAT_PENALTY)
    apply_penalty(logits, generated_ids, repetition_penalty)

    logits[SPECIAL_BLOCK_IDS] = -1e9

    logits = logits / max(temperature, 1e-5)
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    cumulative_probs = np.cumsum(sorted_probs)

    cutoff = np.searchsorted(cumulative_probs, top_p) + 1
    top_indices = sorted_indices[:cutoff]
    top_probs = sorted_probs[:cutoff]
    top_probs /= np.sum(top_probs)

    return int(np.random.choice(top_indices, p=top_probs))


class MurakamiChatSession:
    def __init__(self, max_turns=MAX_HISTORY_TURNS, debug=False):
        self.user_history = deque(maxlen=max_turns)
        self.recent_bot_token_ids = deque(maxlen=60)
        self.debug = debug

    def reset(self):
        self.user_history.clear()
        self.recent_bot_token_ids.clear()

    def retrieve_context(self, search_query: str) -> list[tuple[str, float | None]]:
        """Holt Kandidaten aus ChromaDB, filtert extrem kurze Sätze und ergänzt Nachbarsätze."""
        results = collection.query(
            query_texts=[search_query],
            n_results=max(TOP_K_CONTEXT, CHROMA_CANDIDATE_RESULTS),
        )
        ids = results["ids"][0] if results and results.get("ids") else []
        docs = results["documents"][0] if results and results.get("documents") else []
        distances = results["distances"][0] if results and results.get("distances") else []

        selected_passages = []
        seen_passages = set()
        used_sids = set()

        for i, doc in enumerate(docs):
            clean_doc = doc.strip()
            if len(clean_doc) < MIN_RETRIEVED_CHARS:
                continue

            sid = int(ids[i]) if i < len(ids) and str(ids[i]).isdigit() else -1
            # Verhindert überlappende Treffer aus direkt benachbarten Sätzen
            if sid != -1 and any(abs(sid - prev_sid) <= 1 for prev_sid in used_sids):
                continue

            expanded = expand_with_neighbors(sid, clean_doc) if sid != -1 else clean_doc
            if expanded in seen_passages:
                continue

            seen_passages.add(expanded)
            if sid != -1:
                used_sids.add(sid)
            dist = distances[i] if i < len(distances) else None
            selected_passages.append((expanded, dist))

            if len(selected_passages) >= TOP_K_CONTEXT:
                break

        return selected_passages

    def reply(self, user_input, temperature=DEFAULT_TEMPERATURE):
        clean_input = normalize_text(user_input)
        self.user_history.append(clean_input)

        search_query = " ".join(self.user_history)
        passages_with_dist = self.retrieve_context(search_query)
        context_text = " ".join(passage for passage, _ in passages_with_dist)

        enc_seq = build_encoder_sequence(
            clean_input, context_text, tkn_to_idx, MAX_ENC_LEN
        )

        if self.debug:
            unk_count = enc_seq.count(unk_id)
            curr_len = len(encode_text(clean_input, tkn_to_idx, unk_id))
            ctx_len = max(0, len(enc_seq) - curr_len - 2) if context_text else 0
            print("\n[DEBUG]")
            print(f"  Chroma-Query : {search_query}")
            for i, (passage, dist) in enumerate(passages_with_dist):
                dist_str = f" (Distanz: {dist:.4f})" if dist is not None else ""
                print(f"  Passage {i+1}{dist_str}: {passage}")
            print(f"  Encoder-Tokens: {len(enc_seq)}/{MAX_ENC_LEN} (Kontext: {ctx_len}, Input: {curr_len}, <UNK>: {unk_count})")

        enc_np = np.full((1, MAX_ENC_LEN), pad_id, dtype=np.int32)
        enc_np[0, :len(enc_seq)] = enc_seq
        enc_tensor = tf.constant(enc_np, dtype=tf.int32)

        dec_np = np.full((1, MAX_DEC_LEN), pad_id, dtype=np.int32)
        dec_np[0, 0] = sos_id

        generated_model_ids = []
        for step in range(MAX_DEC_LEN - 1):
            dec_tensor = tf.constant(dec_np, dtype=tf.int32)
            logits_all = fast_forward(enc_tensor, dec_tensor).numpy()
            logits = logits_all[0, step]

            next_id = sample_top_p(
                logits,
                generated_model_ids,
                recent_bot_ids=self.recent_bot_token_ids,
                temperature=temperature,
            )
            if next_id == eos_id:
                break
            generated_model_ids.append(next_id)
            dec_np[0, step + 1] = next_id

        self.recent_bot_token_ids.extend(generated_model_ids)
        return decode_tokens(generated_model_ids, idx_to_tkn)


if __name__ == "__main__":
    chat = MurakamiChatSession(max_turns=MAX_HISTORY_TURNS, debug=False)
    current_temp = DEFAULT_TEMPERATURE
    print(f"Murakami-Chat bereit! (Geladener Stand: Epoche {get_current_epoch()} | Temp: {current_temp})")
    print("Befehle: '/debug', '/reload', '/reset', '/temp 0.7', 'exit'")

    while True:
        user_text = input("\nDu: ").strip()
        cmd = user_text.lower()

        if cmd in ("exit", "quit"):
            break
        if cmd == "/debug":
            chat.debug = not chat.debug
            status = "AKTIVIERT" if chat.debug else "DEAKTIVIERT"
            print(f"--- Debug-Modus {status} ---")
            continue
        if cmd == "/reset":
            chat.reset()
            print("--- Gedächtnis gelöscht ---")
            continue
        if cmd.startswith("/temp "):
            try:
                current_temp = float(cmd.split()[1])
                print(f"--- Temperatur auf {current_temp} gesetzt ---")
            except (IndexError, ValueError):
                print("--- Nutzung: /temp 0.65 ---")
            continue
        if cmd == "/reload":
            print("--- Lade Modell-Checkpoint neu... ---")
            try:
                fast_forward = build_inference_fn()
                print(f"--- Erfolgreich aktualisiert (Stand: Epoche {get_current_epoch()}) ---")
            except Exception as e:
                print(f"--- Fehler beim Neuladen (evtl. wird gerade gespeichert): {e} ---")
            continue
        if not user_text:
            continue

        answer = chat.reply(user_text, temperature=current_temp)
        print(f"Bot: {answer}")
