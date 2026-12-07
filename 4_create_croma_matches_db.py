import os
import pickle
import re
import chromadb
from sqlalchemy import func
from database_read_write import Context, Sentence, get_sqlite_session


def normalize_for_chroma(text: str) -> str:
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('’', "'").replace('“', '"').replace('”', '"')
    return text.strip()


corpus_session = get_sqlite_session('corpus')
matches_session = get_sqlite_session('chroma_matches')
matches_session.query(Context).delete()
matches_session.commit()

chroma_client = chromadb.PersistentClient(path='chroma')
collection = chroma_client.get_or_create_collection(name='sentences')

if collection.count() == 0:
    raise RuntimeError("ChromaDB 'sentences' ist leer. Bitte zuerst Schritt 3 ausführen.")

config_file = 'config'
if os.path.exists(config_file):
    with open(config_file, 'rb') as file:
        max_id = pickle.load(file)
else:
    max_id = corpus_session.query(func.max(Sentence.id)).scalar() or 0
    with open(config_file, 'wb') as file:
        pickle.dump(max_id, file)

print(f'Maximale Satz-ID: {max_id}')

batch_size = 500
top_k_context = 3

for start_id in range(1, max_id + 1, batch_size):
    end_id = min(start_id + batch_size - 1, max_id)
    sentence_objs = (
        corpus_session.query(Sentence)
        .filter(Sentence.id >= start_id, Sentence.id <= end_id)
        .order_by(Sentence.id)
        .all()
    )

    if not sentence_objs:
        continue

    query_texts = [normalize_for_chroma(obj.sentence) for obj in sentence_objs]
    results = collection.query(query_texts=query_texts, n_results=10)

    context_objs = []
    for idx, obj in enumerate(sentence_objs):
        matched_ids = results['ids'][idx]
        matched_docs = results['documents'][idx]

        selected_snippets = []
        for m_id_str, m_doc in zip(matched_ids, matched_docs):
            m_id = int(m_id_str)
            # Eigenen Satz und direkten Nachfolgesatz (Zielwert) ausschließen
            if m_id == obj.id or m_id == obj.id + 1:
                continue

            selected_snippets.append(m_doc.strip())
            if len(selected_snippets) >= top_k_context:
                break

        context_str = ' '.join(selected_snippets)
        context_objs.append(Context(sentence_id=obj.id, context=context_str))

    matches_session.add_all(context_objs)
    matches_session.commit()
    print(f'Verarbeitet: {min(100.0, end_id / max_id * 100):.2f}%')

matches_session.close()
corpus_session.close()
print('chroma_matches.db erfolgreich erstellt.')
