import hashlib
import random
import time
from itertools import groupby

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from constants import (
    CORPUS_DB_NAME,
    GEMINI_MODEL_NAME,
    MAX_QA_PAIRS_PER_RUN,
    QA_CHUNK_SIZE,
    QA_DB_NAME,
    QA_PAIRS_PER_CHUNK,
    QA_REQUEST_DELAY_SEC,
)
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import normalize_text

MAX_RETRIES = 4
MIN_CHUNK_SENTENCES = 2


class DailyQuotaReached(Exception):
    """Wird ausgelöst, wenn das tägliche API-Kontingent erschöpft ist."""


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


def compute_text_fingerprint(text: str) -> str:
    """Erzeugt einen eindeutigen SHA-256-Hash für eine normalisierte Buchpassage."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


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


def load_existing_fingerprints(qa_session) -> set[str]:
    """Lädt SHA-256-Fingerabdrücke aller bereits in qa_pairs_corpus.db gespeicherten Passagen."""
    rows = qa_session.query(QAPair.context).distinct().all()
    fingerprints = {
        compute_text_fingerprint(normalize_text(context))
        for (context,) in rows
        if context
    }
    if fingerprints:
        print(
            f"{len(fingerprints)} eindeutige Passagen bereits in "
            f"'{QA_DB_NAME}.db' vorhanden – werden übersprungen."
        )
    return fingerprints


def load_unprocessed_chunks(
    corpus_session,
    existing_fingerprints: set[str],
) -> list[tuple[list[Sentence], str]]:
    """Lädt Sätze aus corpus.db, bildet Chunks und filtert bekannte Fingerabdrücke aus."""
    sentences = (
        corpus_session.query(Sentence)
        .order_by(Sentence.book_id, Sentence.id)
        .all()
    )
    if not sentences:
        return []

    unprocessed_chunks: list[tuple[list[Sentence], str]] = []
    for _, book_sentences_iter in groupby(sentences, key=lambda s: s.book_id):
        book_sentences = list(book_sentences_iter)
        for start in range(0, len(book_sentences), QA_CHUNK_SIZE):
            chunk = book_sentences[start : start + QA_CHUNK_SIZE]
            if len(chunk) < MIN_CHUNK_SENTENCES:
                continue

            passage = normalize_text(" ".join(s.sentence for s in chunk))
            fingerprint = compute_text_fingerprint(passage)

            if fingerprint not in existing_fingerprints:
                unprocessed_chunks.append((chunk, passage))

    return unprocessed_chunks


def generate_qa_with_retry(
    client: genai.Client,
    passage: str,
    passage_index: int,
) -> list[GeneratedQA]:
    """Sendet eine Passage mit exponentiellem Backoff an die Gemini-API."""
    for attempt in range(1, MAX_RETRIES + 1):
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
            time.sleep(QA_REQUEST_DELAY_SEC)
            parsed: QABatch = response.parsed
            return parsed.items if parsed and parsed.items else []

        except APIError as error:
            if error.code in (400, 401, 403, 404):
                raise RuntimeError(
                    f"Kritischer API-Fehler ({error.code}): {error.message}"
                ) from error

            if error.code == 429:
                error_msg = str(error.message or "").lower()
                if "perday" in error_msg or "per day" in error_msg:
                    raise DailyQuotaReached from error

                print(
                    f"Minutenlimit (429) bei Passage {passage_index} "
                    f"(Versuch {attempt}/{MAX_RETRIES}) – warte 60s..."
                )
                time.sleep(60.0)
            else:
                wait_sec = 5.0 * attempt
                print(
                    f"API-Fehler ({error.code}) bei Passage {passage_index} "
                    f"(Versuch {attempt}/{MAX_RETRIES}) – warte {wait_sec:.0f}s..."
                )
                time.sleep(wait_sec)

        except Exception as error:
            wait_sec = 5.0 * attempt
            print(
                f"Fehler bei Passage {passage_index} "
                f"(Versuch {attempt}/{MAX_RETRIES}): {error} – warte {wait_sec:.0f}s..."
            )
            time.sleep(wait_sec)

    return []


def save_qa_items(
    qa_session,
    chunk: list[Sentence],
    passage: str,
    items: list[GeneratedQA],
) -> list[QAPair]:
    """Speichert generierte Q/A-Paare in der separaten Q/A-Datenbank."""
    first_sentence = chunk[0]
    qa_objects = [
        QAPair(
            book_id=first_sentence.book_id,
            source_sentence_id=first_sentence.id,
            context=passage,
            question=normalize_text(item.question),
            answer=normalize_text(item.answer),
        )
        for item in items
        if item.question.strip() and item.answer.strip()
    ]
    if qa_objects:
        qa_session.add_all(qa_objects)
        qa_session.commit()
    return qa_objects


def main():
    from private_constants import GEMINI_API_KEY

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY in private_constants.py ist leer!")

    client = genai.Client(api_key=GEMINI_API_KEY)

    with (
        get_sqlite_session(CORPUS_DB_NAME) as corpus_session,
        get_sqlite_session(QA_DB_NAME) as qa_session,
    ):
        existing_fingerprints = load_existing_fingerprints(qa_session)
        chunks = load_unprocessed_chunks(corpus_session, existing_fingerprints)

        if not chunks:
            print("Keine unverarbeiteten Passagen vorhanden.")
            return

        random.shuffle(chunks)
        print(
            f"Generiere englische QA-Paare für {len(chunks)} zufällig "
            f"verteilte Passagen mit '{GEMINI_MODEL_NAME}'..."
        )

        total_created = 0
        last_example: QAPair | None = None

        for passage_index, (chunk, passage) in enumerate(chunks, start=1):
            try:
                items = generate_qa_with_retry(client, passage, passage_index)
            except DailyQuotaReached:
                print(
                    f"\nTageslimit (RPD) erreicht bei Passage {passage_index}. "
                    f"Bisher {total_created} neue QA-Paare gespeichert."
                )
                return

            if not items:
                print(
                    f"Passage {passage_index} (Satz-ID {chunk[0].id}) "
                    f"übersprungen (keine gültigen Antworten erhalten)."
                )
                continue

            saved_pairs = save_qa_items(qa_session, chunk, passage, items)
            if saved_pairs:
                total_created += len(saved_pairs)
                last_example = saved_pairs[0]
                existing_fingerprints.add(compute_text_fingerprint(passage))

            if passage_index % 10 == 0 or passage_index == len(chunks):
                print(
                    f"Fortschritt: {passage_index}/{len(chunks)} Passagen | "
                    f"{total_created} QA-Paare gespeichert."
                )
                if last_example:
                    print(f"  Beispiel Q: {last_example.question}")
                    print(f"  Beispiel A: {last_example.answer}")
                    last_example = None

            if (
                MAX_QA_PAIRS_PER_RUN is not None
                and total_created >= MAX_QA_PAIRS_PER_RUN
            ):
                print(
                    f"\nHartes Limit von {MAX_QA_PAIRS_PER_RUN} QA-Paaren "
                    f"erreicht ({total_created} gespeichert). Beende Durchlauf."
                )
                break

    print(
        f"Fertig! Insgesamt {total_created} neue QA-Paare in "
        f"'db/{QA_DB_NAME}.db' gespeichert."
    )


if __name__ == "__main__":
    main()
