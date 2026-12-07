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

max_id = corpus_session.query(func.max(Sentence.id)).scalar()
if not max_id:
    raise RuntimeError("Die Datenbank 'corpus' ist leer.")

batch_size = 1000
for start_id in range(1, max_id + 1, batch_size):
    end_id = start_id + batch_size
    from_db = corpus_session.query(Sentence).filter(
        and_(Sentence.id >= start_id, Sentence.id < end_id)
    ).all()

    if not from_db:
        continue

    sentences = [normalize_for_chroma(s.sentence) for s in from_db]
    ids = [str(s.id) for s in from_db]

    collection.add(documents=sentences, ids=ids)
    print(f'{min(100.0, (end_id - 1) / max_id * 100):.2f}%')

corpus_session.close()
print('ChromaDB erfolgreich aufgebaut.')
