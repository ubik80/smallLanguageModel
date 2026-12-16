import pickle
from constants import CORPUS_DB_NAME, DICTS_PATH, SPECIAL_TOKENS
from database_read_write import QAPair, Sentence, get_sqlite_session
from text_utils import get_bpe

corpus_session = get_sqlite_session(CORPUS_DB_NAME)
bpe = get_bpe()

tkn_to_idx = {tkn: i for i, tkn in enumerate(SPECIAL_TOKENS)}
idx_to_tkn = {i: tkn for i, tkn in enumerate(SPECIAL_TOKENS)}
current_idx = len(SPECIAL_TOKENS)

sentences = corpus_session.query(Sentence.sentence).all()
qa_rows = corpus_session.query(QAPair.question, QAPair.answer).all()
corpus_session.close()

if not sentences:
    raise RuntimeError(f"Die Datenbank '{CORPUS_DB_NAME}' ist leer. Bitte zuerst Schritt 0 ausführen.")

all_texts = [text for (text,) in sentences if text]
for q, a in qa_rows:
    if q:
        all_texts.append(q)
    if a:
        all_texts.append(a)

for text in all_texts:
    for tid in bpe.encode(text):
        if tid not in tkn_to_idx:
            tkn_to_idx[tid] = current_idx
            idx_to_tkn[current_idx] = tid
            current_idx += 1

print(f"Vokabulargröße: {len(tkn_to_idx)} (inkl. {len(qa_rows)} QA-Paare)")

with open(DICTS_PATH, 'wb') as f:
    pickle.dump({
        'tkn_to_idx': tkn_to_idx,
        'idx_to_tkn': idx_to_tkn,
        'vocab_size': len(tkn_to_idx)
    }, f)

print(f"{DICTS_PATH} erfolgreich gespeichert.")
