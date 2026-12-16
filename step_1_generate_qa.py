import random
import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field
from constants import (
    CORPUS_DB_NAME,
    GEMINI_MODEL_NAME,
    QA_CHUNK_SIZE,
    QA_PAIRS_PER_CHUNK,
    QA_REQUEST_DELAY_SEC,
)
from private_constants import GEMINI_API_KEY
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import normalize_text

class GeneratedQA(BaseModel):
    question: str = Field(description="A short, natural conversational question in English referring to the passage.")
    answer: str = Field(description="A concise, atmospheric reply in English written in the same literary style as the passage (max 25 words).")

class QABatch(BaseModel):
    items: list[GeneratedQA]

def build_prompt(passage: str, num_pairs: int) -> str:
    return (
        f"You are an assistant creating conversational training data from English novels.\n"
        f"Based on the book passage below, create exactly {num_pairs} short, natural questions from a conversation partner "
        f"and a direct, stylistically fitting reply from the narrator's/character's perspective.\n\n"
        f"Rules:\n"
        f"- Write strictly in English.\n"
        f"- Use the vocabulary and tone of the passage whenever possible.\n"
        f"- Keep both questions and answers brief and concise (1 sentence each, max 20-25 words).\n"
        f"- Avoid meta-references like 'According to the text' or 'In the passage'.\n\n"
        f"Book passage:\n\"{passage}\""
    )

def main():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY in private_constants.py ist leer!")

    client = genai.Client(api_key=GEMINI_API_KEY)
    session = get_sqlite_session(CORPUS_DB_NAME)

    # Bereits verarbeitete Start-Satz-IDs laden, damit nichts doppelt generiert wird
    processed_ids = {
        sid for (sid,) in session.query(QAPair.source_sentence_id).distinct().all()
        if sid is not None
    }
    if processed_ids:
        print(f"{len(processed_ids)} Passagen bereits in der Datenbank vorhanden – werden übersprungen.")

    sentences = (
        session.query(Sentence)
        .order_by(Sentence.book_id, Sentence.id)
        .all()
    )

    if not sentences:
        print("Keine Sätze in der Datenbank gefunden.")
        session.close()
        return

    # Alle Sätze nach Buch gruppieren und in Chunks zerlegen
    chunks = []
    current_book = None
    buffer = []

    for s in sentences:
        if s.book_id != current_book:
            if len(buffer) >= 2 and buffer[0].id not in processed_ids:
                chunks.append(buffer)
            buffer = [s]
            current_book = s.book_id
        else:
            buffer.append(s)
            if len(buffer) == QA_CHUNK_SIZE:
                if buffer[0].id not in processed_ids:
                    chunks.append(buffer)
                buffer = []

    if len(buffer) >= 2 and buffer[0].id not in processed_ids:
        chunks.append(buffer)

    if not chunks:
        print("Alle Passagen wurden bereits für QA-Paare verarbeitet.")
        session.close()
        return

    # Chunks zufällig mischen, damit alle Bücher gleichmäßig abgedeckt werden
    random.shuffle(chunks)

    print(f"Generiere englische QA-Paare für {len(chunks)} zufällig verteilte Passagen mit '{GEMINI_MODEL_NAME}'...")

    total_created = 0
    max_retries = 4

    for idx, chunk in enumerate(chunks, start=1):
        passage = normalize_text(" ".join(item.sentence for item in chunk))
        first_sid = chunk[0].id
        book_id = chunk[0].book_id

        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL_NAME,
                    contents=build_prompt(passage, QA_PAIRS_PER_CHUNK),
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QABatch,
                        temperature=0.7,
                    ),
                )

                parsed: QABatch = response.parsed
                if parsed and parsed.items:
                    qa_objs = [
                        QAPair(
                            book_id=book_id,
                            source_sentence_id=first_sid,
                            context=passage,
                            question=normalize_text(item.question),
                            answer=normalize_text(item.answer),
                        )
                        for item in parsed.items
                        if item.question.strip() and item.answer.strip()
                    ]
                    session.add_all(qa_objs)
                    session.commit()
                    total_created += len(qa_objs)

                time.sleep(QA_REQUEST_DELAY_SEC)
                break

            except APIError as e:
                if e.code in (400, 401, 403, 404):
                    session.close()
                    raise RuntimeError(f"Kritischer API-Fehler ({e.code}): {e.message}") from e

                if e.code == 429:
                    err_msg = str(e.message or "")
                    if "PerDay" in err_msg or "per day" in err_msg.lower():
                        print(f"\nTageslimit (RPD) erreicht bei Passage {idx}. Bisher {total_created} neue QA-Paare gespeichert.")
                        session.close()
                        return
                    print(f"Minutenlimit (429) bei Passage {idx} (Versuch {attempt}/{max_retries}) – warte 60s...")
                    time.sleep(60.0)
                else:
                    wait_sec = 5.0 * attempt
                    print(f"API-Fehler ({e.code}) bei Passage {idx} (Versuch {attempt}/{max_retries}) – warte {wait_sec:.0f}s...")
                    time.sleep(wait_sec)

            except Exception as e:
                wait_sec = 5.0 * attempt
                print(f"Fehler bei Passage {idx} (Versuch {attempt}/{max_retries}): {e} – warte {wait_sec:.0f}s...")
                time.sleep(wait_sec)
        else:
            print(f"Passage {idx} (Satz-ID {first_sid}) nach {max_retries} Versuchen übersprungen.")

        if idx % 10 == 0 or idx == len(chunks):
            print(f"Fortschritt: {idx}/{len(chunks)} Passagen | {total_created} QA-Paare gespeichert.")

    session.close()
    print(f"Fertig! Insgesamt {total_created} neue QA-Paare in '{CORPUS_DB_NAME}.db' gespeichert.")

if __name__ == "__main__":
    main()
