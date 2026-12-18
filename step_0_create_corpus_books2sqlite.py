import hashlib
import os
from os import listdir
from os.path import isfile

from pypdf import PdfReader

from constants import BOOKS_DIR, CORPUS_DB_NAME
from database_read_write import Book, Sentence, get_sqlite_session
from text_utils import clean_book_text, split_into_sentences


def compute_pdf_hash(file_path: str) -> str:
    """Berechnet einen schnellen SHA-256-Hash der PDF-Datei."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as file_stream:
        for chunk in iter(lambda: file_stream.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    os.makedirs(BOOKS_DIR, exist_ok=True)
    pdf_files = sorted(
        file_name
        for file_name in listdir(BOOKS_DIR)
        if isfile(os.path.join(BOOKS_DIR, file_name))
        and file_name.lower().endswith(".pdf")
    )

    if not pdf_files:
        print(f"Warnung: Keine PDF-Dateien im Ordner '{BOOKS_DIR}' gefunden.")
        return

    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        existing_hashes = {
            row[0] for row in corpus_session.query(Book.file_hash).all()
        }

        for file_name in pdf_files:
            file_path = os.path.join(BOOKS_DIR, file_name)
            file_hash = compute_pdf_hash(file_path)

            if file_hash in existing_hashes:
                print(
                    f"[ÜBERSPRUNGEN] '{file_name}' ist bereits in der Datenbank."
                )
                continue

            print(f"[NEU] Lese '{file_name}' ein...")
            reader = PdfReader(file_path)
            page_texts = [page.extract_text() or "" for page in reader.pages]

            book_text = clean_book_text("\n".join(page_texts))
            sentences = split_into_sentences(book_text)

            if not sentences:
                print(f"Buch '{file_name}': keine gültigen Sätze gefunden.")
                continue

            new_book = Book(filename=file_name, file_hash=file_hash)
            corpus_session.add(new_book)
            corpus_session.flush()

            sentence_objects = [
                Sentence(book_id=new_book.id, sentence=sentence)
                for sentence in sentences
            ]
            print(
                f"Beispiel aus {file_name} (book_id={new_book.id}): "
                f"{sentence_objects[0].sentence.strip()}"
            )
            corpus_session.add_all(sentence_objects)
            corpus_session.commit()
            existing_hashes.add(file_hash)
            print(
                f"Buch '{file_name}' (book_id={new_book.id}): "
                f"{len(sentence_objects)} Sätze hinzugefügt."
            )


if __name__ == "__main__":
    main()
