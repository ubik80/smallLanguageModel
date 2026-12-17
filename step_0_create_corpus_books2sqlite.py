import os
from os import listdir
from os.path import isfile

from pypdf import PdfReader
from sqlalchemy import text

from constants import BOOKS_DIR, CORPUS_DB_NAME
from database_read_write import Sentence, get_sqlite_session
from text_utils import clean_book_text, split_into_sentences


def main():
    for config_file in ("config", "config_corpus.pkl"):
        if os.path.exists(config_file):
            os.remove(config_file)

    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        corpus_session.query(Sentence).delete()

        try:
            corpus_session.execute(
                text("DELETE FROM sqlite_sequence WHERE name = 'SENTENCE';")
            )
        except Exception:
            pass
        corpus_session.commit()

        os.makedirs(BOOKS_DIR, exist_ok=True)
        pdf_files = sorted(
            file_name
            for file_name in listdir(BOOKS_DIR)
            if isfile(os.path.join(BOOKS_DIR, file_name))
            and file_name.lower().endswith(".pdf")
        )

        if not pdf_files:
            print(f"Warnung: Keine PDF-Dateien im Ordner '{BOOKS_DIR}' gefunden.")

        for book_index, file_name in enumerate(pdf_files, start=1):
            reader = PdfReader(os.path.join(BOOKS_DIR, file_name))
            page_texts = [page.extract_text() or "" for page in reader.pages]

            book_text = clean_book_text("\n".join(page_texts))
            sentences = split_into_sentences(book_text)

            if not sentences:
                print(
                    f"Buch {book_index} ({file_name}): keine gültigen Sätze gefunden."
                )
                continue

            sentence_objects = [
                Sentence(book_id=book_index, sentence=sentence)
                for sentence in sentences
            ]
            print(f"Beispiel aus {file_name}: {sentence_objects[0].sentence.strip()}")
            corpus_session.add_all(sentence_objects)
            corpus_session.commit()
            print(
                f"Buch {book_index} ({file_name}): "
                f"{len(sentence_objects)} Sätze hinzugefügt."
            )


if __name__ == "__main__":
    main()
