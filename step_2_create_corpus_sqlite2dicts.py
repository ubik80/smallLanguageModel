import os
import pickle

from constants import (
    CORPUS_DB_NAME,
    DICTS_PATH,
    MODEL_PATH,
    QA_DB_NAME,
    SPECIAL_TOKENS,
)
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import get_bpe


def main():
    if os.path.exists(DICTS_PATH) and os.path.exists(MODEL_PATH):
        with open(DICTS_PATH, "rb") as vocab_file:
            existing_vocab = pickle.load(vocab_file)
        print(
            f"Bestehendes Modell '{MODEL_PATH}' gefunden. "
            f"Vokabular ({existing_vocab['vocab_size']} Tokens) bleibt eingefroren, "
            "damit die Modellgewichte kompatibel bleiben."
        )
        return

    with (
        get_sqlite_session(CORPUS_DB_NAME) as corpus_session,
        get_sqlite_session(QA_DB_NAME) as qa_session,
    ):
        sentence_rows = corpus_session.query(Sentence.sentence).all()
        qa_rows = qa_session.query(QAPair.question, QAPair.answer).all()

    bpe = get_bpe()
    unique_bpe_ids = set()

    for (sentence_text,) in sentence_rows:
        if sentence_text:
            unique_bpe_ids.update(bpe.encode(sentence_text))

    for question_text, answer_text in qa_rows:
        if question_text:
            unique_bpe_ids.update(bpe.encode(question_text))
        if answer_text:
            unique_bpe_ids.update(bpe.encode(answer_text))

    sorted_bpe_ids = sorted(unique_bpe_ids)
    token_to_index = {}
    index_to_token = {}

    for index, special_token in enumerate(SPECIAL_TOKENS):
        token_to_index[special_token] = index
        index_to_token[index] = special_token

    offset = len(SPECIAL_TOKENS)
    for idx, bpe_id in enumerate(sorted_bpe_ids):
        token_index = offset + idx
        token_to_index[bpe_id] = token_index
        index_to_token[token_index] = bpe_id

    vocab_size = len(token_to_index)
    vocab_payload = {
        "token_to_index": token_to_index,
        "index_to_token": index_to_token,
        "vocab_size": vocab_size,
    }

    with open(DICTS_PATH, "wb") as vocab_file:
        pickle.dump(vocab_payload, vocab_file)

    print(
        f"Vokabular mit {vocab_size} Tokens aus {len(sentence_rows)} Sätzen "
        f"und {len(qa_rows)} QA-Paaren gespeichert in '{DICTS_PATH}'."
    )


if __name__ == "__main__":
    main()
