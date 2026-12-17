import chromadb
from sqlalchemy import and_, func

from constants import CHROMA_COLLECTION_NAME, CHROMA_PATH, CORPUS_DB_NAME
from database_read_write import Sentence, get_sqlite_session
from text_utils import normalize_text


def main():
    with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
        client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=chromadb.Settings(allow_reset=True),
        )
        client.reset()
        collection = client.create_collection(CHROMA_COLLECTION_NAME)

        max_sentence_id = corpus_session.query(func.max(Sentence.id)).scalar()
        if not max_sentence_id:
            raise RuntimeError(f"Die Datenbank '{CORPUS_DB_NAME}' ist leer.")

        batch_size = 1000
        for batch_start_id in range(1, max_sentence_id + 1, batch_size):
            batch_end_id = batch_start_id + batch_size
            batch_sentences = (
                corpus_session.query(Sentence)
                .filter(
                    and_(
                        Sentence.id >= batch_start_id,
                        Sentence.id < batch_end_id,
                    )
                )
                .all()
            )

            if not batch_sentences:
                continue

            documents = [
                normalize_text(sentence.sentence) for sentence in batch_sentences
            ]
            sentence_ids = [str(sentence.id) for sentence in batch_sentences]

            collection.add(documents=documents, ids=sentence_ids)
            progress = min(
                100.0,
                (batch_end_id - 1) / max_sentence_id * 100,
            )
            print(f"{progress:.2f}%")

    print("ChromaDB erfolgreich aufgebaut.")


if __name__ == "__main__":
    main()
