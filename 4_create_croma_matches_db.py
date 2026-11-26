import pickle
import os
from database_read_write import Sentence, Context, get_sqlite_session, get_chroma_collection
from sqlalchemy import and_, func

matches_session = get_sqlite_session('chroma_matches')
matches_session.query(Context).delete()
corpus_session = get_sqlite_session('corpus')
chroma_collection = get_chroma_collection('sentences', 'sentences')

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
    end_id = start_id + 100
    from_db = corpus_session.query(Sentence).filter(and_(Sentence.id >= start_id, Sentence.id < end_id)).all()
    start_id = end_id
    if len(from_db) == 0: break
    for sentence in from_db:
        context = chroma_collection.query(query_texts=[sentence.sentence,], n_results=4)
        #print(sentence.sentence)
        #print(context['documents'][0][0])
        #print(context['documents'][0][1])
        #print(context['documents'][0][2])
        #print(context['documents'][0][3])
        documents = context['documents'][0][1:4]
        context = ' '.join([document for document in documents])
        #print(context)
        new_context = Context(context=context, sentence_id=sentence.id)
        matches_session.add(new_context)
    matches_session.commit()
    print(f'{start_id / max_id * 100:.2f}' + '%')

matches_session.commit()
matches_session.close()
corpus_session.close()
