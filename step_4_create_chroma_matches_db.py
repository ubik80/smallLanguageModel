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


def main():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(CHROMA_COLLECTION_NAME)

    # Bereits berechnete sentence_ids laden
    with get_sqlite_session(MATCHES_DB_NAME) as matches_session:
        existing_ids = {
            row[0] for row in matches_session.query(Context.sentence_id).all()
        }

    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        max_sentence_id = corpus_session.query(func.max(Sentence.id)).scalar()
        if not max_sentence_id:
            raise RuntimeError(f"Die Datenbank '{CORPUS_DB_NAME}' ist leer.")

        book_ids = [
            row[0] for row in corpus_session.query(Sentence.book_id).distinct().all()
        ]

        query_batch_size = 256
        added_count = 0

        for book_id in book_ids:
            all_book_sentences = (
                corpus_session.query(Sentence)
                .filter(Sentence.book_id == book_id)
                .order_by(Sentence.id)
                .all()
            )

            new_sentences = [
                s for s in all_book_sentences if s.id not in existing_ids
            ]

            if not new_sentences:
                print(f"Buch ID {book_id}: Übersprungen (bereits vollständig).")
                continue

            print(f"Buch ID {book_id}: Verarbeite {len(new_sentences)} neue Sätze in Batches...")

            with get_sqlite_session(MATCHES_DB_NAME) as matches_session:
                for start_idx in range(0, len(new_sentences), query_batch_size):
                    batch = new_sentences[start_idx : start_idx + query_batch_size]
                    valid_sentences = [
                        s for s in batch if normalize_text(s.sentence)
                    ]
                    if not valid_sentences:
                        continue

                    batch_id_strs = [str(s.id) for s in valid_sentences]

                    # Gespeicherte Embeddings direkt aus ChromaDB holen (spart Neuberechnung!)
                    stored = collection.get(
                        ids=batch_id_strs,
                        include=["embeddings"],
                    )
                    emb_map = dict(zip(stored["ids"], stored["embeddings"]))

                    query_sentences = [
                        s for s in valid_sentences if str(s.id) in emb_map
                    ]
                    if not query_sentences:
                        continue

                    query_embeddings = [emb_map[str(s.id)] for s in query_sentences]

                    # Alle 256 Vektoren auf einmal abfragen
                    results = collection.query(
                        query_embeddings=query_embeddings,
                        n_results=CHROMA_CANDIDATE_RESULTS,
                        where={"book_id": book_id},
                        include=["documents"],
                    )

                    pending_matches = []
                    for i, sentence in enumerate(query_sentences):
                        matched_ids = [int(id_str) for id_str in results["ids"][i]]
                        matched_docs = results["documents"][i]

                        filtered_docs = [
                            doc
                            for m_id, doc in zip(matched_ids, matched_docs)
                            if m_id not in (sentence.id, sentence.id + 1)
                        ]

                        top_docs = filtered_docs[:TOP_K_CONTEXT]
                        pending_matches.append(
                            Context(
                                sentence_id=sentence.id,
                                context=" ".join(top_docs),
                            )
                        )

                    if pending_matches:
                        matches_session.bulk_save_objects(pending_matches)
                        matches_session.commit()
                        added_count += len(pending_matches)

                    done = min(start_idx + query_batch_size, len(new_sentences))
                    print(f"  Buch ID {book_id}: {done}/{len(new_sentences)} erledigt")

    print(f"Chroma matches aktualisiert ({added_count} neue Einträge hinzugefügt).")


if __name__ == "__main__":
    main()
