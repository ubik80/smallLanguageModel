import chromadb
from sqlalchemy import func
from constants import (
    CHROMA_CANDIDATE_RESULTS,
    CHROMA_COLLECTION_NAME,
    CHROMA_PATH,
    CORPUS_DB_NAME,
    MATCHES_DB_NAME,
    TOP_K_CONTEXT,
)
from database_read_write import Context, Sentence, get_sqlite_session
from text_utils import normalize_text

corpus_session = get_sqlite_session(CORPUS_DB_NAME)
matches_session = get_sqlite_session(MATCHES_DB_NAME)
matches_session.query(Context).delete()
matches_session.commit()

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

if collection.count() == 0:
    raise RuntimeError(f"ChromaDB '{CHROMA_COLLECTION_NAME}' ist leer. Bitte zuerst Schritt 3 ausführen.")

max_id = corpus_session.query(func.max(Sentence.id)).scalar() or 0
print(f'Maximale Satz-ID: {max_id}')

batch_size = 500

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

    query_texts = [normalize_text(obj.sentence) for obj in sentence_objs]
    results = collection.query(query_texts=query_texts, n_results=CHROMA_CANDIDATE_RESULTS)

    context_objs = []
    for idx, obj in enumerate(sentence_objs):
        matched_ids = results['ids'][idx]
        matched_docs = results['documents'][idx]

        selected_snippets = []
        for m_id_str, m_doc in zip(matched_ids, matched_docs):
            m_id = int(m_id_str)
            if m_id == obj.id or m_id == obj.id + 1:
                continue

            selected_snippets.append(m_doc.strip())
            if len(selected_snippets) >= TOP_K_CONTEXT:
                break

        context_str = ' '.join(selected_snippets)
        context_objs.append(Context(sentence_id=obj.id, context=context_str))

    matches_session.add_all(context_objs)
    matches_session.commit()
    print(f'Verarbeitet: {min(100.0, end_id / max_id * 100):.2f}%')

matches_session.close()
corpus_session.close()
print(f'{MATCHES_DB_NAME}.db erfolgreich erstellt.')

