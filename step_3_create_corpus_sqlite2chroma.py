import chromadb
from sqlalchemy import and_, func
from constants import CHROMA_COLLECTION_NAME, CHROMA_PATH, CORPUS_DB_NAME
from database_read_write import Sentence, get_sqlite_session
from text_utils import normalize_text

corpus_session = get_sqlite_session(CORPUS_DB_NAME)
client = chromadb.PersistentClient(path=CHROMA_PATH, settings=chromadb.Settings(allow_reset=True))
client.reset()
collection = client.create_collection(CHROMA_COLLECTION_NAME)

max_id = corpus_session.query(func.max(Sentence.id)).scalar()
if not max_id:
    raise RuntimeError(f"Die Datenbank '{CORPUS_DB_NAME}' ist leer.")

batch_size = 1000
for start_id in range(1, max_id + 1, batch_size):
    end_id = start_id + batch_size
    from_db = corpus_session.query(Sentence).filter(
        and_(Sentence.id >= start_id, Sentence.id < end_id)
    ).all()

    if not from_db:
        continue

    sentences = [normalize_text(s.sentence) for s in from_db]
    ids = [str(s.id) for s in from_db]

    collection.add(documents=sentences, ids=ids)
    print(f'{min(100.0, (end_id - 1) / max_id * 100):.2f}%')

corpus_session.close()
print('ChromaDB erfolgreich aufgebaut.')

