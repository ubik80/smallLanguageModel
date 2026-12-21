import os
from collections import deque
from dataclasses import dataclass
from typing import Callable

import chromadb
import numpy as np
import tensorflow as tf

from constants import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PATH,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DICTS_PATH,
    MAX_DEC_LEN,
    MAX_ENC_LEN,
    MAX_HISTORY_TURNS,
    MODEL_PATH,
    TOP_K_CONTEXT,
)
from text_utils import (
    build_encoder_sequence,
    decode_tokens,
    load_vocab,
    normalize_text,
)
from transformer_layers import CUSTOM_OBJECTS


@dataclass
class ChatRuntime:
    tkn_to_idx: dict
    idx_to_tkn: dict
    pad_id: int
    unk_id: int
    sos_id: int
    eos_id: int
    sep_id: int
    model: tf.keras.Model
    collection: chromadb.Collection
    predict_step: Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


@dataclass(frozen=True)
class CommandResult:
    handled: bool
    should_exit: bool
    debug_mode: bool


def get_custom_objects() -> dict:
    return CUSTOM_OBJECTS


def build_predict_fn(
    model: tf.keras.Model,
) -> Callable[[tf.Tensor, tf.Tensor], tf.Tensor]:
    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, MAX_ENC_LEN], dtype=tf.int32),
            tf.TensorSpec(shape=[1, MAX_DEC_LEN], dtype=tf.int32),
        ]
    )
    def predict_step(enc_input, dec_input):
        return model([enc_input, dec_input], training=False)

    return predict_step


def load_model_and_stepper() -> tuple[
    tf.keras.Model, Callable[[tf.Tensor, tf.Tensor], tf.Tensor]
]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modell '{MODEL_PATH}' nicht gefunden. Bitte zuerst step_5_train_model.py ausführen."
        )
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=get_custom_objects(),
        compile=False,
    )
    predict_step = build_predict_fn(model)
    return model, predict_step


def load_chat_runtime() -> ChatRuntime:
    if not os.path.exists(DICTS_PATH):
        raise FileNotFoundError(
            f"Vokabular '{DICTS_PATH}' nicht gefunden. Bitte zuerst step_2 ausführen."
        )

    tkn_to_idx, idx_to_tkn, _ = load_vocab(DICTS_PATH)
    pad_id = tkn_to_idx["<PAD>"]
    unk_id = tkn_to_idx["<UNK>"]
    sos_id = tkn_to_idx["<SOS>"]
    eos_id = tkn_to_idx["<EOS>"]
    sep_id = tkn_to_idx["<SEP>"]

    model, predict_step = load_model_and_stepper()

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

    return ChatRuntime(
        tkn_to_idx=tkn_to_idx,
        idx_to_tkn=idx_to_tkn,
        pad_id=pad_id,
        unk_id=unk_id,
        sos_id=sos_id,
        eos_id=eos_id,
        sep_id=sep_id,
        model=model,
        collection=collection,
        predict_step=predict_step,
    )


def retrieve_context(
    runtime: ChatRuntime, query_text: str
) -> tuple[list[str], list[float]]:
    clean_query = normalize_text(query_text)
    if not clean_query:
        return [], []

    total_docs = runtime.collection.count()
    if total_docs == 0:
        return [], []

    n_results = min(TOP_K_CONTEXT, total_docs)
    results = runtime.collection.query(
        query_texts=[clean_query],
        n_results=n_results,
        include=["documents", "distances"],
    )

    if not results or not results["documents"] or not results["documents"][0]:
        return [], []

    docs = results["documents"][0]
    distances = results["distances"][0] if results.get("distances") else []
    return docs, distances


def sample_top_p(
    logits: np.ndarray,
    generated_ids: list[int],
    forbidden_ids: set[int],
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
) -> int:
    logits = logits.astype(np.float64).copy()

    # Verbotene Sonderzeichen (<PAD>, <UNK>, <SOS>, <SEP>) ausmaskieren
    for token_id in forbidden_ids:
        if 0 <= token_id < len(logits):
            logits[token_id] = -1e9

    # Repetition Penalty auf bereits generierte Tokens anwenden
    if repetition_penalty != 1.0 and generated_ids:
        for token_id in set(generated_ids):
            if 0 <= token_id < len(logits) and logits[token_id] > -1e8:
                if logits[token_id] > 0:
                    logits[token_id] /= repetition_penalty
                else:
                    logits[token_id] *= repetition_penalty

    # Temperatur-Skalierung
    temp = max(temperature, 1e-5)
    logits = logits / temp

    # Numerisch stabiler Softmax
    logits -= np.max(logits)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits)

    # Top-p (Nucleus) Filtering
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    cumulative_probs = np.cumsum(sorted_probs)

    cutoff_mask = cumulative_probs > top_p
    # Mindestens das wahrscheinlichste Token behalten
    if len(cutoff_mask) > 0:
        cutoff_mask[0] = False
    sorted_probs[cutoff_mask] = 0.0

    prob_sum = np.sum(sorted_probs)
    if prob_sum <= 0.0 or np.isnan(prob_sum):
        return int(sorted_indices[0])

    sorted_probs /= prob_sum
    chosen_idx = np.random.choice(sorted_indices, p=sorted_probs)
    return int(chosen_idx)


def generate_response(
    runtime: ChatRuntime,
    enc_ids: list[int],
) -> tuple[str, list[int]]:
    # Encoder-Input auf fixe Länge MAX_ENC_LEN padden
    padded_enc = np.full((1, MAX_ENC_LEN), runtime.pad_id, dtype=np.int32)
    enc_slice = enc_ids[:MAX_ENC_LEN]
    padded_enc[0, : len(enc_slice)] = enc_slice

    # Decoder startet mit <SOS>
    dec_tokens = [runtime.sos_id]
    forbidden_ids = {
        runtime.pad_id,
        runtime.unk_id,
        runtime.sos_id,
        runtime.sep_id,
    }

    for step in range(MAX_DEC_LEN - 1):
        padded_dec = np.full((1, MAX_DEC_LEN), runtime.pad_id, dtype=np.int32)
        padded_dec[0, : len(dec_tokens)] = dec_tokens

        logits = runtime.predict_step(
            tf.convert_to_tensor(padded_enc),
            tf.convert_to_tensor(padded_dec),
        )
        next_token_logits = logits[0, step, :].numpy()

        next_id = sample_top_p(
            logits=next_token_logits,
            generated_ids=dec_tokens[1:],
            forbidden_ids=forbidden_ids,
        )

        if next_id == runtime.eos_id:
            break

        dec_tokens.append(next_id)

    response_ids = dec_tokens[1:]
    response_text = decode_tokens(response_ids, runtime.idx_to_tkn)
    return response_text, response_ids


def print_debug_info(
    runtime: ChatRuntime,
    docs: list[str],
    distances: list[float],
    enc_ids: list[int],
    resp_ids: list[int],
) -> None:
    print("\n--- [DEBUG INFO] ---")
    print(f"ChromaDB Treffer ({len(docs)}):")
    if not docs:
        print("  (keine Treffer / Collection leer)")
    for idx, doc in enumerate(docs):
        dist_str = f"{distances[idx]:.4f}" if idx < len(distances) else "n/a"
        print(f"  [{idx + 1}] (dist={dist_str}): {doc}")

    unk_count = sum(1 for tid in enc_ids if tid == runtime.unk_id)
    unk_ratio = (unk_count / len(enc_ids) * 100.0) if enc_ids else 0.0
    print(
        f"Encoder Tokens: {len(enc_ids)}/{MAX_ENC_LEN} | "
        f"<UNK>-Anteil: {unk_count} ({unk_ratio:.1f}%)"
    )
    print(f"Decoder Tokens: {len(resp_ids)}/{MAX_DEC_LEN - 1}")
    print("--------------------\n")


def print_ready_message(runtime: ChatRuntime) -> None:
    print(
        f"Bereit! Vokabular: {len(runtime.tkn_to_idx)} Tokens | "
        f"ChromaDB Einträge: {runtime.collection.count()}"
    )
    print(
        "Befehle: /debug (Details an/aus), /reload (Modell neu laden), "
        "/reset (Historie löschen), exit\n"
    )


def read_user_input() -> str | None:
    try:
        return input("Du: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nChat beendet.")
        return None


def handle_command(
    user_input: str,
    runtime: ChatRuntime,
    history: deque[str],
    debug_mode: bool,
) -> CommandResult:
    command = user_input.lower()

    if command in ("exit", "quit"):
        print("Chat beendet.")
        return CommandResult(handled=True, should_exit=True, debug_mode=debug_mode)

    if command == "/debug":
        debug_mode = not debug_mode
        state = "AN" if debug_mode else "AUS"
        print(f"[System] Debug-Modus ist jetzt {state}.\n")
        return CommandResult(handled=True, should_exit=False, debug_mode=debug_mode)

    if command == "/reset":
        history.clear()
        print("[System] Gesprächsverlauf gelöscht.\n")
        return CommandResult(handled=True, should_exit=False, debug_mode=debug_mode)

    if command == "/reload":
        try:
            print("[System] Lade aktuellen Modell-Checkpoint neu...")
            runtime.model, runtime.predict_step = load_model_and_stepper()
            print("[System] Modell erfolgreich aktualisiert!\n")
        except Exception as error:
            print(f"[Fehler] Konnte Modell nicht neu laden: {error}\n")
        return CommandResult(handled=True, should_exit=False, debug_mode=debug_mode)

    return CommandResult(handled=False, should_exit=False, debug_mode=debug_mode)


def process_chat_turn(
    user_input: str,
    runtime: ChatRuntime,
    history: deque[str],
    debug_mode: bool,
) -> None:
    rag_query = " ".join([*history, user_input])
    docs, distances = retrieve_context(runtime, rag_query)
    context_text = " ".join(docs)

    enc_ids = build_encoder_sequence(
        current_text=user_input,
        context_text=context_text,
        tkn_to_idx=runtime.tkn_to_idx,
        max_enc_len=MAX_ENC_LEN,
    )

    response_text, response_ids = generate_response(runtime, enc_ids)
    response_text = response_text or "..."
    print(f"Bot: {response_text}\n")

    if debug_mode:
        print_debug_info(runtime, docs, distances, enc_ids, response_ids)

    history.extend((user_input, response_text))


def main() -> None:
    print("Lade Chat-Runtime (Vokabular, Modell & ChromaDB)...")
    runtime = load_chat_runtime()
    print_ready_message(runtime)

    debug_mode = False
    history = deque(maxlen=MAX_HISTORY_TURNS * 2)

    while True:
        user_input = read_user_input()
        if user_input is None:
            break

        if not user_input:
            continue

        result = handle_command(user_input, runtime, history, debug_mode)
        debug_mode = result.debug_mode
        if result.should_exit:
            break
        if result.handled:
            continue

        process_chat_turn(user_input, runtime, history, debug_mode)


if __name__ == "__main__":
    main()