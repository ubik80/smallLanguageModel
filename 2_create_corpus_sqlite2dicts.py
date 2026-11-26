import tiktoken as ttk
import pickle
import os
from database_read_write import Sentence, get_sqlite_session
from sqlalchemy import and_, func

corpus_session = get_sqlite_session('corpus')
encoding = ttk.get_encoding("p50k_base")
tkns_count = dict()

if not os.path.exists('config'):
    with open('config', 'wb') as fp:
        config = dict()
        config['max_sentence_id'] = corpus_session.query(func.max(Sentence.id)).one()[0]
        pickle.dump(config, fp)
with open('config', 'rb') as fp:
    config = pickle.load(fp)
    max_id = config['max_sentence_id']

start_id = 0
while True:
    end_id = start_id + 100000
    from_db = corpus_session.query(Sentence).filter(and_(Sentence.id >= start_id, Sentence.id < end_id)).all()
    start_id = end_id
    if len(from_db) == 0: break
    sentences = [sentence.sentence for sentence in from_db]
    sentences = [sentence.lower() for sentence in sentences]
    for sentence in sentences:
        enc = encoding.encode(sentence)
        tkns = [encoding.decode([e]) for e in enc]
        for tkn in tkns:
            if not tkn in tkns_count:
                tkns_count[tkn] = 1
            else:
                tkns_count[tkn] += 1
    print(f'{start_id / max_id * 100:.2f}' + '%')

corpus_session.close()

sorted_tkns = sorted(tkns_count.items(), key=lambda item: -item[1])
sorted_tkns = [item[0] for item in list(sorted_tkns)]

print ('number of tkns: ' + str(len(sorted_tkns)))
if len(sorted_tkns) > 10000:
    sorted_tkns = sorted_tkns[:10000]
print ('number of tkns: ' + str(len(sorted_tkns)))

idx = 0
tkn_to_idx = dict()
idx_to_tkn = dict()
for tkn in sorted_tkns:
    tkn_to_idx[tkn] = idx
    idx_to_tkn[idx] = tkn
    idx += 1

print ('number of tkns: ' + str(len(tkn_to_idx)))
print ('number of tkns: ' + str(len(idx_to_tkn)))

with open('tkn_to_idx.dat', 'wb') as fp:
    pickle.dump(tkn_to_idx, fp)

with open('idx_to_tkn.dat', 'wb') as fp:
    pickle.dump(idx_to_tkn, fp)

