import pickle
import tiktoken
from database_read_write import Sentence, get_sqlite_session

corpus_session = get_sqlite_session('corpus')
bpe = tiktoken.get_encoding("p50k_base")

# <PAD> MUSS Index 0 haben, da im Modell mask_zero=True verwendet wird
special_tokens = [
    "<PAD>", "<CLS>", "<UNK>", "<SOS>", "<EOS>", "<SEP>"
]

tkn_to_idx = {tkn: i for i, tkn in enumerate(special_tokens)}
idx_to_tkn = {i: tkn for i, tkn in enumerate(special_tokens)}
current_idx = len(special_tokens)

sentences = corpus_session.query(Sentence.sentence).all()
corpus_session.close()

if not sentences:
    raise RuntimeError("Die Datenbank 'corpus' ist leer. Bitte zuerst Schritt 1 ausführen.")

for (text,) in sentences:
    if not text:
        continue
    token_ids = bpe.encode(text)
    for tid in token_ids:
        if tid not in tkn_to_idx:
            tkn_to_idx[tid] = current_idx
            idx_to_tkn[current_idx] = tid
            current_idx += 1

print(f"Vokabulargröße: {len(tkn_to_idx)}")

with open('corpus_dicts.pkl', 'wb') as f:
    pickle.dump({
        'tkn_to_idx': tkn_to_idx,
        'idx_to_tkn': idx_to_tkn,
        'vocab_size': len(tkn_to_idx)
    }, f)

print("corpus_dicts.pkl erfolgreich gespeichert.")
