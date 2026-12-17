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
    with (
        get_sqlite_session(CORPUS_DB_NAME) as corpus_session,
        get_sqlite_session(MATCHES_DB_NAME) as matches_session,
    ):
        matches_session.query(Context).delete()
        matches_session.commit()

        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

        if collection.count() == 0:
            raise RuntimeError(
                f"ChromaDB '{CHROMA_COLLECTION_NAME}' ist leer. "
                "Bitte zuerst Schritt 3 ausführen."
            )

        max_sentence_id = corpus_session.query(func.max(Sentence.id)).scalar() or 0
        print(f"Maximale Satz-ID: {max_sentence_id}")

        batch_size = 500
        for batch_start_id in range(1, max_sentence_id + 1, batch_size):
            batch_end_id = min(
                batch_start_id + batch_size - 1,
                max_sentence_id,
            )
            sentences = (
                corpus_session.query(Sentence)
                .filter(
                    Sentence.id >= batch_start_id,
                    Sentence.id <= batch_end_id,
                )
                .order_by(Sentence.id)
                .all()
            )

            if not sentences:
                continue

            query_texts = [normalize_text(sentence.sentence) for sentence in sentences]
            results = collection.query(
                query_texts=query_texts,
                n_results=CHROMA_CANDIDATE_RESULTS,
            )

            contexts = []
            for result_index, sentence in enumerate(sentences):
                matched_ids = results["ids"][result_index]
                matched_documents = results["documents"][result_index]
                selected_snippets = []

                for matched_id, matched_document in zip(matched_ids, matched_documents):
                    matched_sentence_id = int(matched_id)
                    if matched_sentence_id in (sentence.id, sentence.id + 1):
                        continue

                    selected_snippets.append(matched_document.strip())
                    if len(selected_snippets) >= TOP_K_CONTEXT:
                        break

                contexts.append(
                    Context(
                        sentence_id=sentence.id,
                        context=" ".join(selected_snippets),
                    )
                )

            matches_session.add_all(contexts)
            matches_session.commit()
            progress = min(
                100.0,
                batch_end_id / max_sentence_id * 100,
            )
            print(f"Verarbeitet: {progress:.2f}%")

    print(f"{MATCHES_DB_NAME}.db erfolgreich erstellt.")


if __name__ == "__main__":
    main()
