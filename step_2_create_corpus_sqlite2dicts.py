import pickle

from constants import CORPUS_DB_NAME, DICTS_PATH, SPECIAL_TOKENS
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import get_bpe


def main():
    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        bpe = get_bpe()
        token_to_index = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        index_to_token = {index: token for index, token in enumerate(SPECIAL_TOKENS)}
        next_index = len(SPECIAL_TOKENS)

        sentence_rows = corpus_session.query(Sentence.sentence).all()
        qa_rows = corpus_session.query(QAPair.question, QAPair.answer).all()

    if not sentence_rows:
        raise RuntimeError(
            f"Die Datenbank '{CORPUS_DB_NAME}' ist leer. "
            "Bitte zuerst Schritt 0 ausführen."
        )

    all_texts = [text for (text,) in sentence_rows if text]
    for question, answer in qa_rows:
        if question:
            all_texts.append(question)
        if answer:
            all_texts.append(answer)

    for source_text in all_texts:
        for token_id in bpe.encode(source_text):
            if token_id not in token_to_index:
                token_to_index[token_id] = next_index
                index_to_token[next_index] = token_id
                next_index += 1

    print(f"Vokabulargröße: {len(token_to_index)} (inkl. {len(qa_rows)} QA-Paare)")

    with open(DICTS_PATH, "wb") as vocab_file:
        pickle.dump(
            {
                "tkn_to_idx": token_to_index,
                "idx_to_tkn": index_to_token,
                "vocab_size": len(token_to_index),
            },
            vocab_file,
        )

    print(f"{DICTS_PATH} erfolgreich gespeichert.")


if __name__ == "__main__":
    main()
