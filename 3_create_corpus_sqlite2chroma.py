import chromadb
import pickle
import os
from database_read_write import Sentence, Context, get_sqlite_session, get_chroma_collection
from sqlalchemy import and_, func

corpus_session = get_sqlite_session('corpus')
client = chromadb.PersistentClient(path="sentences", settings=chromadb.Settings(allow_reset=True))
client.reset()
collection = client.create_collection("sentences")

if not os.path.exists('config'):
    with open('config', 'wb') as fp:
        config = dict()
        config['max_sentence_id'] = corpus_session.query(func.max(Sentence.id)).one()[0]
        pickle.dump(config, fp)
with open('config', 'rb') as fp:
    config = pickle.load(fp)
    max_id = config['max_sentence_id']

start_id = 0
while True:
    end_id = start_id + 1000
    from_db = corpus_session.query(Sentence).filter(and_(Sentence.id >= start_id, Sentence.id < end_id)).all()
    start_id = end_id
    if len(from_db) == 0: break
    sentences = [sentence.sentence for sentence in from_db]
    ids = [str(sentence.id) for sentence in from_db]
    collection.add(documents=sentences, ids=ids)
    print(f'{start_id / max_id * 100:.2f}' + '%')

corpus_session.close()






