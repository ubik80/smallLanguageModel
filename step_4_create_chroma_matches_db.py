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

    # Bereits berechnete sentence_ids laden, um doppelte Abfragen zu vermeiden
    with get_sqlite_session(MATCHES_DB_NAME) as matches_session:
        existing_ids = {
            row[0] for row in matches_session.query(Context.sentence_id).all()
        }

    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        max_sentence_id = corpus_session.query(func.max(Sentence.id)).scalar()
        if not max_sentence_id:
            raise RuntimeError(f"Die Datenbank '{CORPUS_DB_NAME}' ist leer.")

        # Alle einzigartigen book_ids aus der Korpus-Datenbank holen
        book_ids = [
            row[0] for row in corpus_session.query(Sentence.book_id).distinct().all()
        ]

        batch_size = 500
        added_count = 0

        for book_id in book_ids:
            all_book_sentences = (
                corpus_session.query(Sentence)
                .filter(Sentence.book_id == book_id)
                .order_by(Sentence.id)
                .all()
            )

            # Nur Sätze behalten, die noch nicht in chroma_matches.db stehen
            new_sentences = [
                s for s in all_book_sentences if s.id not in existing_ids
            ]

            if not new_sentences:
                print(f"Buch ID {book_id}: Übersprungen (bereits vollständig).")
                continue

            print(f"Buch ID {book_id}: Verarbeite {len(new_sentences)} neue Sätze...")

            with get_sqlite_session(MATCHES_DB_NAME) as matches_session:
                pending_matches = []

                for sentence in new_sentences:
                    normalized_query = normalize_text(sentence.sentence)
                    if not normalized_query:
                        continue

                    results = collection.query(
                        query_texts=[normalized_query],
                        n_results=CHROMA_CANDIDATE_RESULTS,
                        where={"book_id": book_id},
                    )

                    if not results or not results["ids"] or not results["ids"][0]:
                        continue

                    matched_ids = [int(id_str) for id_str in results["ids"][0]]
                    matched_docs = results["documents"][0]

                    # Verhindere Data Leakage (aktueller Satz und direkter Nachfolger)
                    filtered_docs = [
                        doc
                        for m_id, doc in zip(matched_ids, matched_docs)
                        if m_id not in (sentence.id, sentence.id + 1)
                    ]

                    top_docs = filtered_docs[:TOP_K_CONTEXT]
                    context_str = " ".join(top_docs)

                    pending_matches.append(
                        Context(
                            sentence_id=sentence.id,
                            context=context_str,
                        )
                    )
                    added_count += 1

                    # Regelmäßig in Batches wegschreiben, um Speicher zu schonen
                    if len(pending_matches) >= batch_size:
                        matches_session.bulk_save_objects(pending_matches)
                        matches_session.commit()
                        pending_matches.clear()

                if pending_matches:
                    matches_session.bulk_save_objects(pending_matches)
                    matches_session.commit()

    print(f"Chroma matches aktualisiert ({added_count} neue Einträge hinzugefügt).")


if __name__ == "__main__":
    main()
