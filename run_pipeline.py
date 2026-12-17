import shutil
import subprocess
import sys
import time
from pathlib import Path

from constants import (
    CHROMA_PATH,
    CORPUS_DB_NAME,
    DB_DIR,
    DICTS_PATH,
    MATCHES_DB_NAME,
    MODEL_PATH,
    STATE_PATH,
)

PIPELINE_STEPS = [
    (
        "Schritt 0: PDF-Bücher in SQLite-Korpus einlesen",
        "step_0_create_corpus_books2sqlite.py",
    ),
    (
        "Schritt 1: Synthetische Q/A-Paare mit Gemini generieren",
        "step_1_generate_qa.py",
    ),
    (
        "Schritt 2: Vokabular-Dictionaries erstellen",
        "step_2_create_corpus_sqlite2dicts.py",
    ),
    (
        "Schritt 3: Sätze in ChromaDB indizieren",
        "step_3_create_corpus_sqlite2chroma.py",
    ),
    (
        "Schritt 4: Kontext-Matches in SQLite speichern",
        "step_4_create_chroma_matches_db.py",
    ),
    ("Schritt 5: Transformer-Modell trainieren", "step_5_train_model.py"),
]


def clean_artifacts(base_dir: Path, keep_qa: bool = False):
    """Löscht alte Datenbanken, Pickle-Dateien, ChromaDB und alte Modell-Checkpoints."""
    print("\n" + "-" * 65)
    print("[CLEANUP] Bereinige alte Datenbanken, Pickle-Dateien und Checkpoints...")

    db_dir_path = base_dir / DB_DIR
    if keep_qa:
        # Nur Matches-DB löschen, corpus.db (inkl. QA_PAIR) behalten
        matches_db = db_dir_path / f"{MATCHES_DB_NAME}.db"
        if matches_db.exists():
            matches_db.unlink()
            print(f"  Gelöscht: {matches_db}")
    else:
        for db_name in (CORPUS_DB_NAME, MATCHES_DB_NAME):
            db_file = db_dir_path / f"{db_name}.db"
            if db_file.exists():
                db_file.unlink()
                print(f"  Gelöscht: {db_file}")

        if db_dir_path.exists():
            for extra_db in db_dir_path.glob("*.db"):
                extra_db.unlink()
                print(f"  Gelöscht: {extra_db}")

    # Alle Pickle-Dateien im Projektverzeichnis löschen (inkl. DICTS_PATH)
    dicts_file = base_dir / DICTS_PATH
    if dicts_file.exists():
        dicts_file.unlink()
        print(f"  Gelöscht: {dicts_file}")

    for pkl_file in base_dir.glob("*.pkl"):
        pkl_file.unlink()
        print(f"  Gelöscht: {pkl_file}")

    # ChromaDB-Verzeichnis leeren
    chroma_dir = base_dir / CHROMA_PATH
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
        print(f"  Gelöscht: {chroma_dir}/")

    # Alte Modellgewichte & Trainingsstand löschen (verhindert VOCAB_SIZE-Konflikt)
    for artifact in (MODEL_PATH, STATE_PATH):
        art_path = base_dir / artifact
        if art_path.exists():
            art_path.unlink()
            print(f"  Gelöscht: {art_path}")

    print("-" * 65)


def run_pipeline(start_from: int = 0, skip_steps: set[int] | None = None):
    skip_steps = skip_steps or set()
    base_dir = Path(__file__).resolve().parent
    python_exe = sys.executable

    print("=" * 65)
    print(f"Starte Trainings-Pipeline mit Interpreter: {python_exe}")
    print("=" * 65)

    if start_from == 0:
        # Wenn Schritt 1 übersprungen wird, optional QA-Daten nicht versehentlich verlieren
        clean_artifacts(
            base_dir,
            keep_qa=(
                1 in skip_steps
                and (base_dir / DB_DIR / f"{CORPUS_DB_NAME}.db").exists()
            ),
        )

    pipeline_start = time.time()

    for step_idx, (title, script_name) in enumerate(PIPELINE_STEPS):
        if step_idx < start_from or step_idx in skip_steps:
            print(f"\n[ÜBERSPRUNGEN] {title} ({script_name})")
            continue

        script_path = base_dir / script_name
        if not script_path.exists():
            raise FileNotFoundError(f"Skript nicht gefunden: {script_path}")

        print("\n" + "-" * 65)
        print(f"[STARTE] {title}")
        print(f"Datei  : {script_name}")
        print("-" * 65)

        step_start = time.time()
        result = subprocess.run([python_exe, str(script_path)], cwd=base_dir)

        if result.returncode != 0:
            print(
                f"\n[ABBRUCH] '{script_name}' wurde mit Fehlercode {result.returncode} beendet."
            )
            sys.exit(result.returncode)

        elapsed = time.time() - step_start
        print(f"[FERTIG] {title} abgeschlossen in {elapsed:.1f}s.")

    total_elapsed = time.time() - pipeline_start
    print("\n" + "=" * 65)
    print(
        f"Gesamte Pipeline erfolgreich abgeschlossen in {total_elapsed / 60:.1f} Minuten!"
    )
    print("Du kannst den Chat jetzt mit 'python terminal.py' starten.")
    print("=" * 65)


if __name__ == "__main__":
    # Aufruf-Beispiele:
    #   python run_pipeline.py            -> löscht DBs/Pickles/Modell und läuft ab Schritt 0
    #   python run_pipeline.py 2          -> behält DBs und setzt ab Schritt 2 fort
    #   python run_pipeline.py 0 --skip 1 -> überspringt Schritt 1
    arguments = sys.argv[1:]
    start_step = 0
    skipped = set()

    argument_index = 0
    while argument_index < len(arguments):
        if arguments[argument_index] == "--skip" and argument_index + 1 < len(
            arguments
        ):
            skipped.update(
                int(step) for step in arguments[argument_index + 1].split(",")
            )
            argument_index += 2
        else:
            start_step = int(arguments[argument_index])
            argument_index += 1

    run_pipeline(start_from=start_step, skip_steps=skipped)
