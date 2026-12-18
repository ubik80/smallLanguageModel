import random

import numpy as np

from constants import (
    BATCH_SIZE,
    CORPUS_DB_NAME,
    IGNORE_CLASS_ID,
    MATCHES_DB_NAME,
    MAX_DEC_LEN,
    MAX_ENC_LEN,
    QA_DB_NAME,
    QA_SAMPLE_RATIO,
)
from database_read_write import Context, QAPair, Sentence, get_sqlite_session
from text_utils import build_encoder_sequence, encode_text, load_vocab


class DataGenerator:
    def __init__(
        self, batch_size=BATCH_SIZE, max_enc_len=MAX_ENC_LEN, max_dec_len=MAX_DEC_LEN
    ):
        self.batch_size = batch_size
        self.max_enc_len = max_enc_len
        self.max_dec_len = max_dec_len

        self.tkn_to_idx, self.idx_to_tkn, self.vocab_size = load_vocab()

        self.pad_id = self.tkn_to_idx["<PAD>"]
        self.unk_id = self.tkn_to_idx["<UNK>"]
        self.sos_id = self.tkn_to_idx["<SOS>"]
        self.eos_id = self.tkn_to_idx["<EOS>"]

        with get_sqlite_session(CORPUS_DB_NAME) as corpus_session:
            all_sentences = corpus_session.query(
                Sentence.id,
                Sentence.book_id,
                Sentence.sentence,
            ).all()

        with get_sqlite_session(QA_DB_NAME) as qa_session:
            all_qa = qa_session.query(
                QAPair.context,
                QAPair.question,
                QAPair.answer,
            ).all()

        with get_sqlite_session(MATCHES_DB_NAME) as matches_session:
            all_contexts = matches_session.query(
                Context.sentence_id,
                Context.context,
            ).all()

        self.sentences = {
            sid: (book_id, text) for sid, book_id, text in all_sentences if text
        }
        self.contexts = {sid: ctx for sid, ctx in all_contexts if ctx}
        self.qa_pairs = [(ctx or "", q, a) for ctx, q, a in all_qa if q and a]

        self.valid_sids = [
            sid
            for sid, (book_id, _) in self.sentences.items()
            if (sid + 1) in self.sentences and self.sentences[sid + 1][0] == book_id
        ]

        if not self.valid_sids:
            raise RuntimeError("Keine gültigen Satzpaare gefunden. Datenbanken prüfen!")

        print(
            f"DataGenerator bereit: {len(self.valid_sids)} Buch-Satzpaare "
            f"und {len(self.qa_pairs)} QA-Paare geladen."
        )

    def generate_batches(self):
        while True:
            enc_batch = np.full(
                (self.batch_size, self.max_enc_len), self.pad_id, dtype=np.int32
            )
            dec_in_batch = np.full(
                (self.batch_size, self.max_dec_len), self.pad_id, dtype=np.int32
            )
            dec_out_batch = np.full(
                (self.batch_size, self.max_dec_len), IGNORE_CLASS_ID, dtype=np.int32
            )

            for batch_index in range(self.batch_size):
                use_qa = bool(self.qa_pairs) and (random.random() < QA_SAMPLE_RATIO)

                if use_qa:
                    context_text, current_text, target_text = random.choice(
                        self.qa_pairs
                    )
                else:
                    sentence_id = random.choice(self.valid_sids)
                    current_text = self.sentences[sentence_id][1]
                    target_text = self.sentences[sentence_id + 1][1]
                    context_text = self.contexts.get(sentence_id, "")

                enc_seq = build_encoder_sequence(
                    current_text, context_text, self.tkn_to_idx, self.max_enc_len
                )
                enc_batch[batch_index, : len(enc_seq)] = enc_seq

                next_tokens = encode_text(target_text, self.tkn_to_idx, self.unk_id)[
                    : self.max_dec_len - 1
                ]
                decoder_input = [self.sos_id] + next_tokens
                decoder_target = next_tokens + [self.eos_id]

                dec_in_batch[batch_index, : len(decoder_input)] = decoder_input
                dec_out_batch[batch_index, : len(decoder_target)] = decoder_target

            yield (enc_batch, dec_in_batch), dec_out_batch
