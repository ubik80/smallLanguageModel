import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import re
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
import tiktoken
import chromadb
from kerasModel_11_rolling import PositionalEmbedding, TransformerEncoderBlock, TransformerDecoderBlock

MAX_ENC_LEN = 128
MAX_DEC_LEN = 48

with open('corpus_dicts.pkl', 'rb') as f:
    dicts = pickle.load(f)
tkn_to_idx = dicts['tkn_to_idx']
idx_to_tkn = dicts['idx_to_tkn']

pad_id = tkn_to_idx["<PAD>"]
cls_id = tkn_to_idx["<CLS>"]
unk_id = tkn_to_idx["<UNK>"]
sos_id = tkn_to_idx["<SOS>"]
eos_id = tkn_to_idx["<EOS>"]
sep_id = tkn_to_idx["<SEP>"]

SPECIAL_BLOCK_IDS = np.array([pad_id, cls_id, unk_id, sos_id, sep_id], dtype=np.int32)

bpe = tiktoken.get_encoding("p50k_base")

custom_objects = {
    "PositionalEmbedding": PositionalEmbedding,
    "TransformerEncoderBlock": TransformerEncoderBlock,
    "TransformerDecoderBlock": TransformerDecoderBlock,
}
model = keras.models.load_model("model_11.keras", custom_objects=custom_objects, compile=False)

chroma_client = chromadb.PersistentClient(path="chroma")
collection = chroma_client.get_collection("sentences")


@tf.function(
    input_signature=[
        tf.TensorSpec(shape=[1, MAX_ENC_LEN], dtype=tf.int32),
        tf.TensorSpec(shape=[1, MAX_DEC_LEN], dtype=tf.int32),
    ],
    jit_compile=False,
)
def fast_forward(enc_in, dec_in):
    return model([enc_in, dec_in], training=False)


# Graph einmalig beim Start kompilieren (Warm-up)
_dummy_enc = tf.fill([1, MAX_ENC_LEN], tf.constant(pad_id, dtype=tf.int32))
_dummy_dec = tf.fill([1, MAX_DEC_LEN], tf.constant(pad_id, dtype=tf.int32))
_ = fast_forward(_dummy_enc, _dummy_dec)


def normalize_for_chroma(text: str) -> str:
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('’', "'").replace('“', '"').replace('”', '"')
    return text.strip()


def encode_text(text):
    tids = bpe.encode(text)
    return [tkn_to_idx.get(tid, unk_id) for tid in tids]


def sample_top_p(logits, generated_ids, temperature=0.8, top_p=0.9, repetition_penalty=1.2):
    logits = np.array(logits, dtype=np.float64)

    if generated_ids:
        unique_ids = np.fromiter(set(generated_ids), dtype=np.int32)
        pos_mask = logits[unique_ids] > 0
        logits[unique_ids[pos_mask]] /= repetition_penalty
        logits[unique_ids[~pos_mask]] *= repetition_penalty

    logits[SPECIAL_BLOCK_IDS] = -1e9

    logits = logits / max(temperature, 1e-5)
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    cumulative_probs = np.cumsum(sorted_probs)

    cutoff = np.searchsorted(cumulative_probs, top_p) + 1
    top_indices = sorted_indices[:cutoff]
    top_probs = sorted_probs[:cutoff]
    top_probs /= np.sum(top_probs)

    return int(np.random.choice(top_indices, p=top_probs))


def generate_response(user_input):
    clean_input = normalize_for_chroma(user_input)
    results = collection.query(query_texts=[clean_input], n_results=3)
    retrieved_docs = results["documents"][0] if results and results["documents"] else []

    context_str = ' '.join(retrieved_docs)
    context_tokens = []
    if context_str:
        c_tokens = encode_text(context_str)[:(MAX_ENC_LEN // 2) - 1]
        context_tokens = c_tokens + [sep_id]

    question_tokens = encode_text(clean_input)
    enc_seq = (context_tokens + question_tokens)[:MAX_ENC_LEN - 1] + [cls_id]

    enc_np = np.full((1, MAX_ENC_LEN), pad_id, dtype=np.int32)
    enc_np[0, :len(enc_seq)] = enc_seq
    enc_tensor = tf.constant(enc_np, dtype=tf.int32)

    dec_np = np.full((1, MAX_DEC_LEN), pad_id, dtype=np.int32)
    dec_np[0, 0] = sos_id

    generated_model_ids = []
    for step in range(MAX_DEC_LEN - 1):
        dec_tensor = tf.constant(dec_np, dtype=tf.int32)
        logits_all = fast_forward(enc_tensor, dec_tensor).numpy()
        logits = logits_all[0, step]

        next_id = sample_top_p(logits, generated_model_ids)
        if next_id == eos_id:
            break
        generated_model_ids.append(next_id)
        dec_np[0, step + 1] = next_id

    tiktoken_ids = [
        idx_to_tkn[mid] for mid in generated_model_ids
        if isinstance(idx_to_tkn.get(mid), int)
    ]
    return bpe.decode(tiktoken_ids).strip()


if __name__ == "__main__":
    print("Chat bereit! ('exit' zum Beenden)")
    while True:
        user_text = input("\nDu: ").strip()
        if user_text.lower() in ("exit", "quit"):
            break
        if not user_text:
            continue
        answer = generate_response(user_text)
        print(f"Bot: {answer}")
