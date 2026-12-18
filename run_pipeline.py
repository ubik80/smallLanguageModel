import argparse
import os
import shutil
import subprocess
import sys

from constants import (
    CHROMA_PATH,
    CORPUS_DB_NAME,
    DB_DIR,
    DICTS_PATH,
    MATCHES_DB_NAME,
    MODEL_PATH,
    QA_DB_NAME,
    STATE_PATH,
)

PIPELINE_STEPS = [
    (
        0,
        "step_0_create_corpus_books2sqlite.py",
        "PDF-Bücher in SQLite-Korpus einlesen",
    ),
    (
        1,
        "step_1_generate_qa.py",
        "Synthetische Q/A-Paare mit Gemini generieren",
    ),
    (
        2,
        "step_2_create_corpus_sqlite2dicts.py",
        "Subword-Vokabular (corpus_dicts.pkl) erstellen",
    ),
    (
        3,
        "step_3_create_corpus_sqlite2chroma.py",
        "Buchsätze in ChromaDB indexieren",
    ),
    (
        4,
        "step_4_create_chroma_matches_db.py",
        "Kontext-Matches aus ChromaDB berechnen",
    ),
    (
        5,
        "step_5_train_model.py",
        "Encoder-Decoder Transformer trainieren",
    ),
]


def clean_chroma_contents(chroma_dir: str):
    """Leert den Inhalt des Chroma-Ordners, behält aber Ordner und .gitkeep."""
    if not os.path.exists(chroma_dir):
        return

    for entry in os.listdir(chroma_dir):
        if entry == ".gitkeep":
            continue
        entry_path = os.path.join(chroma_dir, entry)
        if os.path.isdir(entry_path):
            shutil.rmtree(entry_path)
        else:
            os.remove(entry_path)

    print(f"  Inhalt geleert (außer .gitkeep): {chroma_dir}/")


def clean_artifacts(full_reset: bool = False):
    """Bereinigt Artefakte nur bei --reset (qa_pairs_corpus.db bleibt immer erhalten)."""
    qa_db_file = os.path.join(DB_DIR, f"{QA_DB_NAME}.db")

    if not full_reset:
        matches_db_file = os.path.join(DB_DIR, f"{MATCHES_DB_NAME}.db")
        print(
            f"[INKREMENTELL] Bestehende Datenbanken ('{qa_db_file}', '{matches_db_file}'), "
            f"'{CHROMA_PATH}/', '{DICTS_PATH}' und '{MODEL_PATH}' bleiben erhalten."
        )
        return

    print(
        f"[FULL RESET] Lösche Buch-Korpus, Chroma-Index, Matches, Vokabular und "
        f"gespeichertes Modell ('{qa_db_file}' bleibt erhalten)..."
    )
    files_to_remove = [
        os.path.join(DB_DIR, f"{CORPUS_DB_NAME}.db"),
        os.path.join(DB_DIR, f"{MATCHES_DB_NAME}.db"),
        DICTS_PATH,
        MODEL_PATH,
        STATE_PATH,
    ]

    for file_path in files_to_remove:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"  Gelöscht: {file_path}")

    clean_chroma_contents(CHROMA_PATH)


def parse_skip_steps(skip_arg: str) -> set[int]:
    """Parst z.B. '1' oder '1,3' in ein Set aus Schritt-Nummern."""
    if not skip_arg:
        return set()
    skipped = set()
    for part in skip_arg.split(","):
        part = part.strip()
        if part:
            try:
                skipped.add(int(part))
            except ValueError as err:
                raise argparse.ArgumentTypeError(
                    f"Ungültige Schritt-Nummer bei --skip: '{part}'"
                ) from err
    return skipped


def main():
    parser = argparse.ArgumentParser(
        description="Führt die gesamte Trainings-Pipeline (Schritte 0 bis 5) aus."
    )
    parser.add_argument(
        "start_from",
        nargs="?",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4, 5],
        help=(
            "Schritt, ab dem gestartet werden soll (Standard: 0). "
            "Bei 0 werden neue Bücher ergänzt und Indizes aktualisiert."
        ),
    )
    parser.add_argument(
        "--skip",
        type=parse_skip_steps,
        default=set(),
        help="Kommagetrennte Liste von Schritten, die übersprungen werden sollen (z.B. --skip 1 oder --skip 3,4).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Löscht bei Start ab 0 auch Buch-DB, Vokabular und trainiertes Modell komplett.",
    )
    args = parser.parse_args()

    python_exe = sys.executable
    print("=" * 65)
    print(f"Starte Trainings-Pipeline mit Interpreter: {python_exe}")
    if args.skip:
        print(f"Überspringe Schritte: {sorted(args.skip)}")
    print("=" * 65)

    if args.start_from == 0:
        clean_artifacts(full_reset=args.reset)

    for step_num, script_name, description in PIPELINE_STEPS:
        if step_num < args.start_from or step_num in args.skip:
            print(f"\n[ÜBERSPRUNGEN] Schritt {step_num}: {description} ({script_name})")
            continue

        print("\n" + "-" * 65)
        print(f"[STARTE] Schritt {step_num}: {description}")
        print(f"Datei  : {script_name}")
        print("-" * 65)

        if not os.path.exists(script_name):
            print(f"FEHLER: Datei '{script_name}' nicht gefunden!")
            sys.exit(1)

        result = subprocess.run([python_exe, script_name])

        if result.returncode != 0:
            print("\n" + "!" * 65)
            print(
                f"FEHLER: Schritt {step_num} ({script_name}) wurde mit Exit-Code {result.returncode} abgebrochen."
            )
            print(
                f"Du kannst die Pipeline nach Behebung des Fehlers mit 'python run_pipeline.py {step_num}' fortsetzen."
            )
            print("!" * 65)
            sys.exit(result.returncode)

    print("\n" + "=" * 65)
    print("PIPELINE ERFOLGREICH ABGESCHLOSSEN!")
    print("=" * 65)


if __name__ == "__main__":
    main()
