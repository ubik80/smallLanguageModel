import os
from os import listdir
from os.path import isfile
import pypdf as pdf
from sqlalchemy import text
from constants import BOOKS_DIR, CORPUS_DB_NAME
from database_read_write import Sentence, get_sqlite_session
from text_utils import clean_book_text, split_into_sentences

for cfg in ('config', 'config_corpus.pkl'):
    if os.path.exists(cfg):
        os.remove(cfg)

corpus_session = get_sqlite_session(CORPUS_DB_NAME)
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
    [f for f in listdir(BOOKS_DIR) if isfile(os.path.join(BOOKS_DIR, f)) and f.lower().endswith('.pdf')]
)

if not pdf_files:
    print(f"Warnung: Keine PDF-Dateien im Ordner '{BOOKS_DIR}' gefunden.")

for book_idx, file_name in enumerate(pdf_files, start=1):
    reader = pdf.PdfReader(os.path.join(BOOKS_DIR, file_name))
    pages = [page.extract_text() or '' for page in reader.pages]

    book = clean_book_text('\n'.join(pages))
    sentences = split_into_sentences(book)

    if not sentences:
        print(f'Buch {book_idx} ({file_name}): keine gültigen Sätze gefunden.')
        continue

    sentence_objs = [Sentence(book_id=book_idx, sentence=s) for s in sentences]
    print(f'Beispiel aus {file_name}: {sentence_objs[0].sentence.strip()}')
    corpus_session.add_all(sentence_objs)
    corpus_session.commit()
    print(f'Buch {book_idx} ({file_name}): {len(sentence_objs)} Sätze hinzugefügt.')

corpus_session.close()

