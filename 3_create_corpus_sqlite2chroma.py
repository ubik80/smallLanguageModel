import re
import chromadb
from sqlalchemy import and_, func
from database_read_write import Sentence, get_sqlite_session


def normalize_for_chroma(text: str) -> str:
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('’', "'").replace('“', '"').replace('”', '"')
    return text.strip()


corpus_session = get_sqlite_session('corpus')
client = chromadb.PersistentClient(path="chroma", settings=chromadb.Settings(allow_reset=True))
client.reset()
collection = client.create_collection("sentences")

max_id = corpus_session.query(func.max(Sentence.id)).one()[0]
if not max_id:
    raise RuntimeError("Die Datenbank 'corpus' ist leer.")

start_id = 1
while True:
    end_id = start_id + 1000
    from_db = corpus_session.query(Sentence).filter(
        and_(Sentence.id >= start_id, Sentence.id < end_id)
    ).all()
    start_id = end_id
    if len(from_db) == 0:
        break

    sentences = [normalize_for_chroma(s.sentence) for s in from_db]
    ids = [str(s.id) for s in from_db]

    collection.add(documents=sentences, ids=ids)
    print(f'{min(100.0, (start_id - 1) / max_id * 100):.2f}%')

corpus_session.close()
print('ChromaDB erfolgreich aufgebaut.')
