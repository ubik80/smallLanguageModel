import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import chromadb
import numpy as np
import tensorflow as tf
from tensorflow import keras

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
from text_utils import (
    build_encoder_sequence,
    decode_tokens,
    encode_text,
    load_vocab,
    normalize_text,
)
from transformer_layers import CUSTOM_OBJECTS

HISTORY_REPEAT_PENALTY = 1.15
MIN_RETRIEVED_CHARS = 35
PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class ChatRuntime:
    token_to_index: dict[str | int, int]
    index_to_token: dict[int, str | int]
    pad_id: int
    unk_id: int
    sos_id: int
    eos_id: int
    special_block_ids: np.ndarray
    sentence_lookup: dict[int, tuple[int, str]]
    inference_fn: Callable[..., tf.Tensor]
    collection: Any


def load_sentence_lookup() -> dict[int, tuple[int, str]]:
    """Lädt Buchsätze für den schnellen Lookup benachbarter Sätze."""
    with get_sqlite_session(CORPUS_DB_NAME) as session:
        rows = session.query(
            Sentence.id,
            Sentence.book_id,
            Sentence.sentence,
        ).all()
    return {
        sentence_id: (book_id, text.strip())
        for sentence_id, book_id, text in rows
        if text
    }


def get_current_epoch() -> int | str:
    state_file = PROJECT_DIR / STATE_PATH
    try:
        with state_file.open("r", encoding="utf-8") as state_stream:
            state = json.load(state_stream)
    except FileNotFoundError:
        return "?"
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        print(f"Warnung: Trainingsstand konnte nicht gelesen werden: {error}")
        return "?"

    completed_epochs = (
        state.get("completed_epochs") if isinstance(state, dict) else None
    )
    if isinstance(completed_epochs, int) and not isinstance(completed_epochs, bool):
        return completed_epochs
    return "?"


def expand_with_neighbors(
    sentence_id: int,
    fallback_document: str,
    sentence_lookup: dict[int, tuple[int, str]],
) -> str:
    """Erweitert einen Treffer um direkte Nachbarsätze aus demselben Buch."""
    entry = sentence_lookup.get(sentence_id)
    if not entry:
        return fallback_document.strip()

    book_id, center_text = entry
    passage_parts = []

    previous_entry = sentence_lookup.get(sentence_id - 1)
    if previous_entry and previous_entry[0] == book_id:
        passage_parts.append(previous_entry[1])

    passage_parts.append(center_text)

    next_entry = sentence_lookup.get(sentence_id + 1)
    if next_entry and next_entry[0] == book_id:
        passage_parts.append(next_entry[1])

    return " ".join(passage_parts)


def build_inference_fn(pad_id: int) -> Callable[..., tf.Tensor]:
    loaded_model = keras.models.load_model(
        MODEL_PATH,
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
    )

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, MAX_ENC_LEN], dtype=tf.int32),
            tf.TensorSpec(shape=[1, MAX_DEC_LEN], dtype=tf.int32),
        ],
        jit_compile=False,
    )
    def fast_forward(encoder_input, decoder_input):
        return loaded_model([encoder_input, decoder_input], training=False)

    dummy_encoder = tf.fill(
        [1, MAX_ENC_LEN],
        tf.constant(pad_id, dtype=tf.int32),
    )
    dummy_decoder = tf.fill(
        [1, MAX_DEC_LEN],
        tf.constant(pad_id, dtype=tf.int32),
    )
    fast_forward(dummy_encoder, dummy_decoder)
    return fast_forward


def load_chat_runtime() -> ChatRuntime:
    token_to_index, index_to_token, _ = load_vocab()
    pad_id = token_to_index["<PAD>"]
    cls_id = token_to_index["<CLS>"]
    unk_id = token_to_index["<UNK>"]
    sos_id = token_to_index["<SOS>"]
    eos_id = token_to_index["<EOS>"]
    sep_id = token_to_index["<SEP>"]

    sentence_lookup = load_sentence_lookup()
    inference_fn = build_inference_fn(pad_id)
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection(CHROMA_COLLECTION_NAME)

    return ChatRuntime(
        token_to_index=token_to_index,
        index_to_token=index_to_token,
        pad_id=pad_id,
        unk_id=unk_id,
        sos_id=sos_id,
        eos_id=eos_id,
        special_block_ids=np.array(
            [pad_id, cls_id, unk_id, sos_id, sep_id],
            dtype=np.int32,
        ),
        sentence_lookup=sentence_lookup,
        inference_fn=inference_fn,
        collection=collection,
    )


def apply_penalty(logits: np.ndarray, token_ids, penalty: float):
    if not token_ids or penalty == 1.0:
        return
    unique_ids = np.fromiter(set(token_ids), dtype=np.int32)
    positive_logits = logits[unique_ids] > 0
    logits[unique_ids[positive_logits]] /= penalty
    logits[unique_ids[~positive_logits]] *= penalty


def sample_top_p(
    logits,
    generated_ids,
    special_block_ids,
    recent_bot_ids=None,
    temperature=DEFAULT_TEMPERATURE,
    top_p=DEFAULT_TOP_P,
    repetition_penalty=DEFAULT_REPETITION_PENALTY,
):
    logits = np.array(logits, dtype=np.float64)

    apply_penalty(logits, recent_bot_ids, HISTORY_REPEAT_PENALTY)
    apply_penalty(logits, generated_ids, repetition_penalty)

    logits[special_block_ids] = -1e9

    logits = logits / max(temperature, 1e-5)
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)

    sorted_indices = np.argsort(probabilities)[::-1]
    sorted_probabilities = probabilities[sorted_indices]
    cumulative_probabilities = np.cumsum(sorted_probabilities)

    cutoff = np.searchsorted(cumulative_probabilities, top_p) + 1
    top_indices = sorted_indices[:cutoff]
    top_probabilities = sorted_probabilities[:cutoff]
    top_probabilities /= np.sum(top_probabilities)

    return int(np.random.choice(top_indices, p=top_probabilities))


class MurakamiChatSession:
    def __init__(
        self,
        runtime: ChatRuntime,
        max_turns=MAX_HISTORY_TURNS,
        debug=False,
    ):
        self.runtime = runtime
        self.user_history = deque(maxlen=max_turns)
        self.recent_bot_token_ids = deque(maxlen=60)
        self.debug = debug

    def reset(self):
        self.user_history.clear()
        self.recent_bot_token_ids.clear()

    def retrieve_context(
        self,
        search_query: str,
    ) -> list[tuple[str, float | None]]:
        """Sucht passende Passagen und ergänzt direkte Nachbarsätze."""
        results = self.runtime.collection.query(
            query_texts=[search_query],
            n_results=max(TOP_K_CONTEXT, CHROMA_CANDIDATE_RESULTS),
        )
        ids = results["ids"][0] if results and results.get("ids") else []
        documents = (
            results["documents"][0] if results and results.get("documents") else []
        )
        distances = (
            results["distances"][0] if results and results.get("distances") else []
        )

        selected_passages = []
        seen_passages = set()
        used_sentence_ids = set()

        for index, document in enumerate(documents):
            clean_document = document.strip()
            if len(clean_document) < MIN_RETRIEVED_CHARS:
                continue

            sentence_id = (
                int(ids[index])
                if index < len(ids) and str(ids[index]).isdigit()
                else -1
            )
            if sentence_id != -1 and any(
                abs(sentence_id - previous_id) <= 1 for previous_id in used_sentence_ids
            ):
                continue

            if sentence_id != -1:
                passage = expand_with_neighbors(
                    sentence_id,
                    clean_document,
                    self.runtime.sentence_lookup,
                )
            else:
                passage = clean_document

            if passage in seen_passages:
                continue

            seen_passages.add(passage)
            if sentence_id != -1:
                used_sentence_ids.add(sentence_id)
            distance = distances[index] if index < len(distances) else None
            selected_passages.append((passage, distance))

            if len(selected_passages) >= TOP_K_CONTEXT:
                break

        return selected_passages

    def reply(self, user_input, temperature=DEFAULT_TEMPERATURE):
        clean_input = normalize_text(user_input)
        self.user_history.append(clean_input)

        search_query = " ".join(self.user_history)
        passages_with_distances = self.retrieve_context(search_query)
        context_text = " ".join(passage for passage, _ in passages_with_distances)

        encoder_sequence = build_encoder_sequence(
            clean_input,
            context_text,
            self.runtime.token_to_index,
            MAX_ENC_LEN,
        )

        if self.debug:
            unknown_count = encoder_sequence.count(self.runtime.unk_id)
            input_token_count = len(
                encode_text(
                    clean_input,
                    self.runtime.token_to_index,
                    self.runtime.unk_id,
                )
            )
            context_token_count = (
                max(0, len(encoder_sequence) - input_token_count - 2)
                if context_text
                else 0
            )
            print("\n[DEBUG]")
            print(f"  Chroma-Query : {search_query}")
            for index, (passage, distance) in enumerate(passages_with_distances):
                distance_text = (
                    f" (Distanz: {distance:.4f})" if distance is not None else ""
                )
                print(f"  Passage {index + 1}{distance_text}: {passage}")
            print(
                f"  Encoder-Tokens: {len(encoder_sequence)}/{MAX_ENC_LEN} "
                f"(Kontext: {context_token_count}, Input: {input_token_count}, "
                f"<UNK>: {unknown_count})"
            )

        encoder_array = np.full(
            (1, MAX_ENC_LEN),
            self.runtime.pad_id,
            dtype=np.int32,
        )
        encoder_array[0, : len(encoder_sequence)] = encoder_sequence
        encoder_tensor = tf.constant(encoder_array, dtype=tf.int32)

        decoder_array = np.full(
            (1, MAX_DEC_LEN),
            self.runtime.pad_id,
            dtype=np.int32,
        )
        decoder_array[0, 0] = self.runtime.sos_id

        generated_model_ids = []
        for step in range(MAX_DEC_LEN - 1):
            decoder_tensor = tf.constant(decoder_array, dtype=tf.int32)
            logits = self.runtime.inference_fn(
                encoder_tensor,
                decoder_tensor,
            ).numpy()[0, step]

            next_token_id = sample_top_p(
                logits,
                generated_model_ids,
                self.runtime.special_block_ids,
                recent_bot_ids=self.recent_bot_token_ids,
                temperature=temperature,
            )
            if next_token_id == self.runtime.eos_id:
                break

            generated_model_ids.append(next_token_id)
            decoder_array[0, step + 1] = next_token_id

        self.recent_bot_token_ids.extend(generated_model_ids)
        return decode_tokens(generated_model_ids, self.runtime.index_to_token)


def main():
    runtime = load_chat_runtime()
    chat = MurakamiChatSession(
        runtime,
        max_turns=MAX_HISTORY_TURNS,
        debug=False,
    )
    current_temperature = DEFAULT_TEMPERATURE
    print(
        f"Murakami-Chat bereit! "
        f"(Geladener Stand: Epoche {get_current_epoch()} | "
        f"Temp: {current_temperature})"
    )
    print("Befehle: '/debug', '/reload', '/reset', '/temp 0.7', 'exit'")

    while True:
        user_text = input("\nDu: ").strip()
        command = user_text.lower()

        if command in ("exit", "quit"):
            break
        if command == "/debug":
            chat.debug = not chat.debug
            status = "AKTIVIERT" if chat.debug else "DEAKTIVIERT"
            print(f"--- Debug-Modus {status} ---")
            continue
        if command == "/reset":
            chat.reset()
            print("--- Gedächtnis gelöscht ---")
            continue
        if command.startswith("/temp "):
            try:
                current_temperature = float(command.split()[1])
                print(f"--- Temperatur auf {current_temperature} gesetzt ---")
            except (IndexError, ValueError):
                print("--- Nutzung: /temp 0.65 ---")
            continue
        if command == "/reload":
            print("--- Lade Modell-Checkpoint neu... ---")
            try:
                runtime.inference_fn = build_inference_fn(runtime.pad_id)
                print(
                    f"--- Erfolgreich aktualisiert "
                    f"(Stand: Epoche {get_current_epoch()}) ---"
                )
            except Exception as error:
                print(
                    f"--- Fehler beim Neuladen "
                    f"(evtl. wird gerade gespeichert): {error} ---"
                )
            continue
        if not user_text:
            continue

        answer = chat.reply(user_text, temperature=current_temperature)
        print(f"Bot: {answer}")


if __name__ == "__main__":
    main()
