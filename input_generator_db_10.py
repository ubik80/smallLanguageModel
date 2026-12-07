import pickle
import random
import numpy as np
import tiktoken
from database_read_write import Context, Sentence, get_sqlite_session


class DataGenerator:
    def __init__(self, batch_size=32, max_enc_len=128, max_dec_len=48):
        self.batch_size = batch_size
        self.max_enc_len = max_enc_len
        self.max_dec_len = max_dec_len
        self.bpe = tiktoken.get_encoding("p50k_base")

        with open('corpus_dicts.pkl', 'rb') as f:
            dicts = pickle.load(f)
        self.tkn_to_idx = dicts['tkn_to_idx']
        self.idx_to_tkn = dicts['idx_to_tkn']
        self.vocab_size = dicts['vocab_size']

        self.pad_id = self.tkn_to_idx["<PAD>"]
        self.cls_id = self.tkn_to_idx["<CLS>"]
        self.unk_id = self.tkn_to_idx["<UNK>"]
        self.sos_id = self.tkn_to_idx["<SOS>"]
        self.eos_id = self.tkn_to_idx["<EOS>"]
        self.sep_id = self.tkn_to_idx["<SEP>"]

        # Daten einmalig in den RAM laden für maximale Trainingsgeschwindigkeit
        corpus_session = get_sqlite_session('corpus')
        all_sentences = corpus_session.query(Sentence.id, Sentence.book_id, Sentence.sentence).all()
        corpus_session.close()

        matches_session = get_sqlite_session('chroma_matches')
        all_contexts = matches_session.query(Context.sentence_id, Context.context).all()
        matches_session.close()

        self.sentences = {sid: (book_id, text) for sid, book_id, text in all_sentences if text}
        self.contexts = {sid: ctx for sid, ctx in all_contexts if ctx}

        # Nur gültige Start-IDs zulassen, bei denen der Nachfolgesatz im selben Buch liegt
        self.valid_sids = [
            sid for sid, (book_id, _) in self.sentences.items()
            if (sid + 1) in self.sentences and self.sentences[sid + 1][0] == book_id
        ]

        if not self.valid_sids:
            raise RuntimeError("Keine gültigen Satzpaare gefunden. Datenbanken prüfen!")

        print(f"DataGenerator bereit: {len(self.valid_sids)} gültige Trainingspaare geladen.")

    def encode_text(self, text):
        if not text:
            return []
        tids = self.bpe.encode(text)
        return [self.tkn_to_idx.get(tid, self.unk_id) for tid in tids]

    def generate_batches(self):
        while True:
            enc_batch = np.full((self.batch_size, self.max_enc_len), self.pad_id, dtype=np.int32)
            dec_in_batch = np.full((self.batch_size, self.max_dec_len), self.pad_id, dtype=np.int32)
            dec_out_batch = np.full((self.batch_size, self.max_dec_len), -100, dtype=np.int32)

            batch_sids = random.choices(self.valid_sids, k=self.batch_size)

            for b, sid in enumerate(batch_sids):
                curr_text = self.sentences[sid][1]
                next_text = self.sentences[sid + 1][1]

                context_text = self.contexts.get(sid, "")
                context_tokens = []
                if context_text:
                    c_tokens = self.encode_text(context_text)[:(self.max_enc_len // 2) - 1]
                    context_tokens = c_tokens + [self.sep_id]

                curr_tokens = self.encode_text(curr_text)
                enc_seq = (context_tokens + curr_tokens)[:self.max_enc_len - 1] + [self.cls_id]
                enc_batch[b, :len(enc_seq)] = enc_seq

                next_tokens = self.encode_text(next_text)[:self.max_dec_len - 1]
                dec_in = [self.sos_id] + next_tokens
                dec_out = next_tokens + [self.eos_id]

                dec_in_batch[b, :len(dec_in)] = dec_in
                dec_out_batch[b, :len(dec_out)] = dec_out

            yield (enc_batch, dec_in_batch), dec_out_batch
