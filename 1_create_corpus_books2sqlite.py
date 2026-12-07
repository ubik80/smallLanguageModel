import os
import re
from os import listdir
from os.path import isfile
import pypdf as pdf
from sqlalchemy import text
from database_read_write import Sentence, get_sqlite_session

for cfg in ('config', 'config_corpus.pkl'):
    if os.path.exists(cfg):
        os.remove(cfg)

corpus_session = get_sqlite_session('corpus')
corpus_session.query(Sentence).delete()

try:
    corpus_session.execute(
        text("DELETE FROM sqlite_sequence WHERE name = 'SENTENCE';")
    )
except Exception:
    pass
corpus_session.commit()

path = 'books/'
os.makedirs(path, exist_ok=True)
list_dir = listdir(path)
pdf_files = sorted(
    [f for f in list_dir if isfile(os.path.join(path, f)) and f.lower().endswith('.pdf')]
)

if not pdf_files:
    print(f"Warnung: Keine PDF-Dateien im Ordner '{path}' gefunden.")

sentence_pattern = re.compile(
    r'(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?<!\betc)(?<!\bz\.B)(?<!\bd\.h)(?<!\bNr)(?<!\d)[^.!?]+[.!?]+(?=\s|$)'
)

for book_idx, file_name in enumerate(pdf_files, start=1):
    reader = pdf.PdfReader(os.path.join(path, file_name))
    pages = [page.extract_text() or '' for page in reader.pages]

    book = '\n'.join(pages)
    # Silbentrennung am Zeilenende wieder zusammenführen
    book = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', book)
    book = book.replace('\n', ' ')
    book = book.replace('" "', ' ')
    book = re.sub(r'\s+', ' ', book)
    book = book.replace('’', "'").replace('“', '"').replace('”', '"')

    regex_match = sentence_pattern.findall(book)
    sentences = [match.strip() + ' ' for match in regex_match if len(match.strip()) > 15]

    if not sentences:
        print(f'Buch {book_idx} ({file_name}): keine gültigen Sätze gefunden.')
        continue

    sentence_objs = [Sentence(book_id=book_idx, sentence=s) for s in sentences]
    print(f'Beispiel aus {file_name}: {sentence_objs[0].sentence.strip()}')
    corpus_session.add_all(sentence_objs)
    corpus_session.commit()
    print(f'Buch {book_idx} ({file_name}): {len(sentence_objs)} Sätze hinzugefügt.')

corpus_session.close()
