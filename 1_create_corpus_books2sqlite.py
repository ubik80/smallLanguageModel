import os
import re
from os import listdir
from os.path import isfile
import pypdf as pdf
from sqlalchemy import text
from database_read_write import Context, Sentence, get_sqlite_session

for cfg in ('config', 'config_corpus.pkl'):
    if os.path.exists(cfg):
        os.remove(cfg)

corpus_session = get_sqlite_session('corpus')
corpus_session.query(Context).delete()
corpus_session.query(Sentence).delete()

try:
    corpus_session.execute(
        text("DELETE FROM sqlite_sequence WHERE name IN ('SENTENCE', 'CONTEXT');")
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

for file_name in pdf_files:
    reader = pdf.PdfReader(os.path.join(path, file_name))
    pages = [page.extract_text() or '' for page in reader.pages]

    book = ' '.join(pages)
    book = book.replace('\n', ' ')
    book = book.replace('" "', ' ')
    book = re.sub(r'\s+', ' ', book)
    book = book.replace('’', "'").replace('“', '"').replace('”', '"')

    regex_match = re.findall(
        r'(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bvs)[^.!?]+[.!?]',
        book,
    )
    sentences = [match.strip() + ' ' for match in regex_match if len(match.strip()) > 15]

    if not sentences:
        print(f'book: {file_name}, keine gültigen Sätze gefunden.')
        continue

    sentence_objs = [Sentence(sentence=s) for s in sentences]
    print(f'Beispiel aus {file_name}: {sentence_objs[0].sentence.strip()}')
    corpus_session.add_all(sentence_objs)
    corpus_session.commit()
    print(f'book: {file_name}, sentences: {len(sentence_objs)} added')

corpus_session.close()
