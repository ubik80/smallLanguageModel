import numpy as np
import pickle
import tiktoken
import random
from sqlalchemy import func
from database_read_write import Sentence, Context, get_sqlite_session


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

        self.corpus_session = get_sqlite_session('corpus')
        self.matches_session = get_sqlite_session('chroma_matches')

        self.max_id = self.corpus_session.query(func.max(Sentence.id)).scalar() or 0

    def encode_text(self, text):
        if not text:
            return []
        tids = self.bpe.encode(text)
        return [self.tkn_to_idx.get(tid, self.unk_id) for tid in tids]

    def get_sentence_text(self, sid):
        if sid is None or sid <= 0 or sid > self.max_id:
            return ""
        res = self.corpus_session.query(Sentence.sentence).filter(Sentence.id == sid).first()
        return res[0] if res and res[0] else ""

    def get_context_text(self, sid):
        res = self.matches_session.query(Context.context).filter(Context.sentence_id == sid).first()
        return res[0] if res and res[0] else ""

    def generate_batches(self):
        while True:
            enc_batch = np.full((self.batch_size, self.max_enc_len), self.pad_id, dtype=np.int32)
            dec_in_batch = np.full((self.batch_size, self.max_dec_len), self.pad_id, dtype=np.int32)
            dec_out_batch = np.full((self.batch_size, self.max_dec_len), -100, dtype=np.int32)

            b = 0
            while b < self.batch_size:
                sid = random.randint(1, self.max_id - 1)
                curr_text = self.get_sentence_text(sid)
                next_text = self.get_sentence_text(sid + 1)

                if not curr_text or not next_text:
                    continue

                context_text = self.get_context_text(sid)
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
                b += 1

            yield (enc_batch, dec_in_batch), dec_out_batch
