import random
import time

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field


from constants import (
    CORPUS_DB_NAME,
    GEMINI_MODEL_NAME,
    MAX_QA_PAIRS_PER_RUN,
    QA_CHUNK_SIZE,
    QA_PAIRS_PER_CHUNK,
    QA_REQUEST_DELAY_SEC,
)
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import normalize_text


class GeneratedQA(BaseModel):
    question: str = Field(
        description=(
            "A short, natural conversational question in English "
            "referring to the passage."
        )
    )
    answer: str = Field(
        description=(
            "A concise, atmospheric reply in English written in the same "
            "literary style as the passage (max 25 words)."
        )
    )


class QABatch(BaseModel):
    items: list[GeneratedQA]


def build_prompt(passage: str, num_pairs: int) -> str:
    return (
        "You are an assistant creating conversational training data from English novels.\n"
        f"Based on the book passage below, create exactly {num_pairs} short, "
        "natural questions from a conversation partner and a direct, "
        "stylistically fitting reply from the narrator's/character's perspective.\n\n"
        "Rules:\n"
        "- Write strictly in English.\n"
        "- Use the vocabulary and tone of the passage whenever possible.\n"
        "- Keep both questions and answers brief and concise "
        "(1 sentence each, max 20-25 words).\n"
        "- Avoid meta-references like 'According to the text' or "
        "'In the passage'.\n\n"
        f'Book passage:\n"{passage}"'
    )


def main():
    from private_constants import GEMINI_API_KEY

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY in private_constants.py ist leer!")

    client = genai.Client(api_key=GEMINI_API_KEY)

    with get_sqlite_session(CORPUS_DB_NAME) as session:
        processed_ids = {
            sentence_id
            for (sentence_id,) in session.query(QAPair.source_sentence_id)
            .distinct()
            .all()
            if sentence_id is not None
        }
        if processed_ids:
            print(
                f"{len(processed_ids)} Passagen bereits in der Datenbank "
                "vorhanden – werden übersprungen."
            )

        sentences = (
            session.query(Sentence).order_by(Sentence.book_id, Sentence.id).all()
        )

        if not sentences:
            print("Keine Sätze in der Datenbank gefunden.")
            return

        chunks = []
        current_book = None
        sentence_buffer = []

        for sentence in sentences:
            if sentence.book_id != current_book:
                if (
                    len(sentence_buffer) >= 2
                    and sentence_buffer[0].id not in processed_ids
                ):
                    chunks.append(sentence_buffer)
                sentence_buffer = [sentence]
                current_book = sentence.book_id
            else:
                sentence_buffer.append(sentence)
                if len(sentence_buffer) == QA_CHUNK_SIZE:
                    if sentence_buffer[0].id not in processed_ids:
                        chunks.append(sentence_buffer)
                    sentence_buffer = []

        if len(sentence_buffer) >= 2 and sentence_buffer[0].id not in processed_ids:
            chunks.append(sentence_buffer)

        if not chunks:
            print("Alle Passagen wurden bereits für QA-Paare verarbeitet.")
            return

        random.shuffle(chunks)
        print(
            f"Generiere englische QA-Paare für {len(chunks)} zufällig "
            f"verteilte Passagen mit '{GEMINI_MODEL_NAME}'..."
        )

        total_created = 0
        max_retries = 4
        last_created_qa = None  # NEU: Merkt sich ein Beispiel aus den neuen QA-Paaren

        for passage_index, chunk in enumerate(chunks, start=1):
            passage = normalize_text(" ".join(sentence.sentence for sentence in chunk))
            first_sentence_id = chunk[0].id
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
                        qa_objects = [
                            QAPair(
                                book_id=book_id,
                                source_sentence_id=first_sentence_id,
                                context=passage,
                                question=normalize_text(item.question),
                                answer=normalize_text(item.answer),
                            )
                            for item in parsed.items
                            if item.question.strip() and item.answer.strip()
                        ]
                        if qa_objects:
                            session.add_all(qa_objects)
                            session.commit()
                            total_created += len(qa_objects)
                            last_created_qa = qa_objects[0]  # NEU: Erstes Paar des aktuellen Batches speichern

                    time.sleep(QA_REQUEST_DELAY_SEC)
                    break

                except APIError as error:
                    if error.code in (400, 401, 403, 404):
                        raise RuntimeError(
                            f"Kritischer API-Fehler ({error.code}): {error.message}"
                        ) from error

                    if error.code == 429:
                        error_message = str(error.message or "")
                        if (
                            "PerDay" in error_message
                            or "per day" in error_message.lower()
                        ):
                            print(
                                f"\nTageslimit (RPD) erreicht bei Passage "
                                f"{passage_index}. Bisher {total_created} "
                                "neue QA-Paare gespeichert."
                            )
                            return
                        print(
                            f"Minutenlimit (429) bei Passage {passage_index} "
                            f"(Versuch {attempt}/{max_retries}) – warte 60s..."
                        )
                        time.sleep(60.0)
                    else:
                        wait_seconds = 5.0 * attempt
                        print(
                            f"API-Fehler ({error.code}) bei Passage "
                            f"{passage_index} (Versuch {attempt}/{max_retries}) "
                            f"– warte {wait_seconds:.0f}s..."
                        )
                        time.sleep(wait_seconds)

                except Exception as error:
                    wait_seconds = 5.0 * attempt
                    print(
                        f"Fehler bei Passage {passage_index} "
                        f"(Versuch {attempt}/{max_retries}): {error} – "
                        f"warte {wait_seconds:.0f}s..."
                    )
                    time.sleep(wait_seconds)
            else:
                print(
                    f"Passage {passage_index} (Satz-ID {first_sentence_id}) "
                    f"nach {max_retries} Versuchen übersprungen."
                )

            if passage_index % 10 == 0 or passage_index == len(chunks):
                print(
                    f"Fortschritt: {passage_index}/{len(chunks)} Passagen | "
                    f"{total_created} QA-Paare gespeichert."
                )
                # NEU: Beispiel-Q/A ausgeben und zurücksetzen, damit kein altes Paar wiederholt wird
                if last_created_qa:
                    print(f"  Beispiel Q: {last_created_qa.question}")
                    print(f"  Beispiel A: {last_created_qa.answer}")
                    last_created_qa = None

            if (MAX_QA_PAIRS_PER_RUN is not None and total_created >= MAX_QA_PAIRS_PER_RUN):
                print(
                    f"\nHartes Limit von {MAX_QA_PAIRS_PER_RUN} QA-Paaren "
                    f"erreicht ({total_created} gespeichert). Beende Durchlauf."
                )
                break

    print(
        f"Fertig! Insgesamt {total_created} neue QA-Paare in "
        f"'{CORPUS_DB_NAME}.db' gespeichert."
    )


if __name__ == "__main__":
    main()
