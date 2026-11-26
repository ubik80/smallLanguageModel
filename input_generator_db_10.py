import random
import numpy as np
import pickle
import os
import tiktoken as ttk

from datetime import datetime
from keras.utils import Sequence
from database_read_write import Sentence, Context, get_sqlite_session
from sqlalchemy import or_, func

encoding = ttk.get_encoding("p50k_base")

class Train_Data_Generator(Sequence):
    def __init__(self, input_length, batch_size, batches_per_epoch, corpus_db_name, context_db_name):
        self.corpus_session = get_sqlite_session(corpus_db_name)
        self.context_session = get_sqlite_session(context_db_name)
        with open('tkn_to_idx.dat', 'rb') as fp:
            self.tkn_to_idx= pickle.load(fp)
        with open('idx_to_tkn.dat', 'rb') as fp:
            self.idx_to_tkn = pickle.load(fp)
            self.idx_to_tkn[10000] = 'CLS'
        if not os.path.exists('config'):
            with open('config', 'wb') as fp:
                config = dict()
                config['max_sentence_id'] = self.corpus_session.query(func.max(Sentence.id)).one()[0]
                pickle.dump(config, fp)
        with open('config', 'rb') as fp:
            config = pickle.load(fp)
            self.max_id = config['max_sentence_id']
        self.input_length = input_length
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.vocab_size = len(self.tkn_to_idx)
        self.padding_idx = self.tkn_to_idx[' ']
        self.cls_idx = max(self.idx_to_tkn.keys()) + 1
        self.idx_to_tkn[self.cls_idx] = 'CLS'
        self.tkn_to_idx['CLS'] = self.cls_idx
        random.seed(datetime.now().timestamp())
        print(f'Number of sentences in {corpus_db_name}: {self.max_id}')
        print(f'Number of tkns: {self.vocab_size}')

    def __len__(self):
        return self.batches_per_epoch

    def on_epoch_end(self):
        return

    def __getitem__(self, index=0):
        sample = [self.next() for _ in range(self.batch_size)]
        input_line = [io[0] for io in sample]
        output_line = [io[1] for io in sample]
        searched_tkn = [io[2] for io in sample]
        output_one_hot = np.zeros((self.batch_size, self.vocab_size), dtype='float')
        for i in range(self.batch_size):
            output_one_hot[i][searched_tkn[i]] = 1.0
        input_line = np.array(input_line, dtype='int')
        output_line = np.array(output_line, dtype='int')
        one_hot = np.array(output_one_hot, dtype='float')
        return (input_line, output_line), one_hot

    def next(self):
        while True:
            rnd_db_id = random.randint(0, self.max_id-1)
            sentences_db = (self.corpus_session
                          .query(Sentence)
                          .where(or_(Sentence.id == rnd_db_id, Sentence.id == rnd_db_id+1))
                          .order_by(Sentence.id)
                          .all())
            contexts_db = (self.context_session
                          .query(Context)
                          .where(Context.sentence_id == rnd_db_id)
                          .all())
            if not sentences_db or len(sentences_db) != 2: continue
            if not contexts_db or len(contexts_db) != 1: continue

            #print(sentences_db[0].sentence)
            #print(sentences_db[1].sentence)

            sentences_db = [sentence.sentence.strip() for sentence in sentences_db]
            sentences_db = [sentence.lower() for sentence in sentences_db]
            sentences_db = [encoding.encode(sentence) for sentence in sentences_db]
            sentences_db = [[encoding.decode([e]) for e in sentence] for sentence in sentences_db]
            sentences_db = [[self.tkn_to_idx[tkn] for tkn in sentence if tkn in self.tkn_to_idx] for sentence in sentences_db]

            #print(contexts_db[0].context)

            context = contexts_db[0].context.strip()
            context = context.lower()
            context = encoding.encode(context)
            context = [encoding.decode([e]) for e in context]
            context = [self.tkn_to_idx[tkn] for tkn in context if tkn in self.tkn_to_idx]

            user_input = sentences_db[0][-self.input_length:]
            context = context[:(self.input_length-len(user_input)-1)] if len(user_input) + 1 < self.input_length else []
            input_line = context + [self.cls_idx] * (self.input_length - len(user_input) - len(context)) + user_input

            ai_answer = sentences_db[1]
            position_tkn = random.randint(0, len(ai_answer)-1)
            searched_tkn = ai_answer[position_tkn]
            ai_answer = ai_answer[:position_tkn][-self.input_length:]
            output_line = [self.cls_idx] * (self.input_length - len(ai_answer)) + ai_answer

            #print(''.join([self.idx_to_tkn[idx] for idx in input_line if idx in self.idx_to_tkn]))
            #print(''.join([self.idx_to_tkn[idx] for idx in output_line if idx in self.idx_to_tkn]))
            #print(self.idx_to_tkn[searched_tkn])

            return [input_line, output_line, searched_tkn]

    def get_vocab_size(self):
        return self.vocab_size


if __name__ == '__main__':
    gen = Train_Data_Generator(input_length=72, batch_size=3, batches_per_epoch=100, corpus_db_name='corpus_hm_txt', context_db_name='chroma_matches')
    (x_fixed, x_floating), y = gen.__getitem__()
    pass

















