import os
import pickle
import re
import chromadb
from database_read_write import Context, Sentence, get_sqlite_session


def normalize_for_chroma(text: str) -> str:
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('’', "'").replace('“', '"').replace('”', '"')
    return text.strip()


corpus_session = get_sqlite_session('corpus')
matches_session = get_sqlite_session('chroma_matches')

matches_session.query(Context).delete()
matches_session.commit()

chroma_client = chromadb.PersistentClient(path='chroma')
collection = chroma_client.get_or_create_collection(name='sentences')

if collection.count() == 0:
    raise RuntimeError("ChromaDB 'sentences' ist leer. Bitte zuerst Schritt 3 ausführen.")

config_file = 'config'
if os.path.exists(config_file):
    with open(config_file, 'rb') as file:
        max_id = pickle.load(file)
else:
    max_id = corpus_session.query(Sentence).count()
    with open(config_file, 'wb') as file:
        pickle.dump(max_id, file)

print(f'Gesamtanzahl Sätze: {max_id}')

batch_size = 500
for start_id in range(1, max_id + 1, batch_size):
    end_id = min(start_id + batch_size - 1, max_id)
    sentence_objs = (
        corpus_session.query(Sentence)
        .filter(Sentence.id >= start_id, Sentence.id <= end_id)
        .order_by(Sentence.id)
        .all()
    )

    if not sentence_objs:
        continue

    query_texts = [normalize_for_chroma(obj.sentence) for obj in sentence_objs]
    results = collection.query(query_texts=query_texts, n_results=10)

    conteimport os.path
from keras.layers import Input, Dense, MultiHeadAttention, LayerNormalization, Add, Dropout, GlobalAveragePooling1D
from keras.models import Model
from keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau, EarlyStopping
from keras_hub.layers import TokenAndPositionEmbedding
from activationLogger import Activation_logger
from input_generator_db_10 import Train_Data_Generator

from keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')

def transformer_block(x, num_heads, key_dim, ff_dim, dropout_rate=0.1, context=None, use_causal_mask=False):
    """
    Standard Transformer-Block (Pre-LN Architektur) für Self-Attention oder Cross-Attention.
    """
    # 1. Attention-Sublayer (Self-Attention wenn context=None, sonst Cross-Attention)
    norm_x = LayerNormalization(epsilon=1e-6)(x)
    if context is None:
        attn_output = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout_rate
        )(query=norm_x, key=norm_x, value=norm_x, use_causal_mask=use_causal_mask)
    else:
        norm_context = LayerNormalization(epsilon=1e-6)(context)
        attn_output = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout_rate
        )(query=norm_x, key=norm_context, value=norm_context, use_causal_mask=use_causal_mask)

    attn_output = Dropout(rate=dropout_rate)(attn_output)
    x = Add()([x, attn_output])  # Erste Residual Connection

    # 2. Feed-Forward-Sublayer
    norm_x2 = LayerNormalization(epsilon=1e-6)(x)
    ffn = Dense(units=ff_dim, activation='gelu')(norm_x2)
    ffn = Dropout(rate=dropout_rate)(ffn)
    ffn = Dense(units=x.shape[-1], activation=None)(ffn)  # Linearer Ausgang!
    ffn = Dropout(rate=dropout_rate)(ffn)

    return Add()([x, ffn])  # Zweite Residual Connection


if __name__ == '__main__':
    weights_file_name = 'model_11_.weights.h5'
    model_file_name = 'model_11.keras'
    sentence_db_name = 'corpus'
    context_db_name = 'chroma_matches'

    batch_size = 100
    batches_per_epoch = 50
    epochs = 50000

    # Bereinigte Hyperparameter
    seq_length = 72
    embedding_length = 256
    num_heads = 8
    key_dim = embedding_length // num_heads  # 32 pro Kopf
    ff_dim = embedding_length * 4  # 1024 (Standard-Faktor 4)
    dropout_rate = 0.1

    gen = Train_Data_Generator(
        input_length=seq_length,
        batch_size=batch_size,
        batches_per_epoch=batches_per_epoch,
        corpus_db_name=sentence_db_name,
        context_db_name=context_db_name
    )
    vocab_size = gen.get_vocab_size()

    # --- 1. Fixed Stream (Kontext aus ChromaDB) ---
    input_fixed = Input(shape=(seq_length,), name='input_fixed')
    x_fixed = TokenAndPositionEmbedding(
        vocabulary_size=vocab_size,
        sequence_length=seq_length,
        embedding_dim=embedding_length
    )(input_fixed)
    x_fixed = Dropout(rate=dropout_rate)(x_fixed)
    x_fixed = transformer_block(x_fixed, num_heads, key_dim, ff_dim, dropout_rate)

    # --- 2. Floating Stream (Aktuelle Sequenz) ---
    input_floating = Input(shape=(seq_length,), name='input_floating')
    x_floating = TokenAndPositionEmbedding(
        vocabulary_size=vocab_size + 1,
        sequence_length=seq_length,
        embedding_dim=embedding_length
    )(input_floating)
    x_floating = Dropout(rate=dropout_rate)(x_floating)
    # Hinweis: Falls Next-Token-Prediction genutzt wird, hier use_causal_mask=True setzen
    x_floating = transformer_block(x_floating, num_heads, key_dim, ff_dim, dropout_rate, use_causal_mask=False)

    # --- 3. Cross-Attention Stream (Floating fragt Fixed ab) ---
    x_cross = transformer_block(
        x_floating, num_heads, key_dim, ff_dim, dropout_rate, context=x_fixed
    )

    # --- 4. Self-Attention Refinement ---
    x_cross = transformer_block(
        x_cross, num_heads, key_dim, ff_dim, dropout_rate, use_causal_mask=False
    )
    x_cross = LayerNormalization(epsilon=1e-6)(x_cross)

    # --- 5. Klassifikations-Kopf (ohne Parameter-Explosion) ---
    # Option A: Mittelwert über alle 72 Tokens (für Satz-/Kontext-Klassifikation)
    pooled = GlobalAveragePooling1D()(x_cross)
    # Option B: Falls exakt das nächste Wort nach Position 72 vorhergesagt wird, nutze stattdessen:
    # pooled = x_cross[:, -1, :]

    dense_out = Dense(units=512, activation='gelu')(pooled)
    dense_out = Dropout(rate=dropout_rate)(dense_out)
    softmax = Dense(units=vocab_size, activation='softmax', dtype='float32')(dense_out)

    # --- Modell kompilieren ---
    model = Model(inputs=[input_fixed, input_floating], outputs=softmax)
    optimizer = Adam(learning_rate=0.0003, clipnorm=1.0)  # Gradient Clipping für stabiles Training

    # Hinweis: Falls y in deinem Generator Integer-IDs (statt One-Hot-Vektoren) sind,
    # ändere loss zu 'sparse_categorical_crossentropy' und metrics zu ['sparse_categorical_accuracy']
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['categorical_accuracy'],
        jit_compile=True
    )

    model.summary()

    if os.path.isfile(weights_file_name):
        model.load_weights(weights_file_name)
    model.save(model_file_name)

    callbacks = [
        Activation_logger(model, weights_file_name),
        ReduceLROnPlateau(monitor='loss', factor=0.5, patience=20, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='loss', patience=100, restore_best_weights=True, verbose=1)
    ]

    model.fit(
        x=gen,
        steps_per_epoch=batches_per_epoch,
        epochs=epochs,
        callbacks=callbacks
    )

    model.save(model_file_name)
xt_objs = []
    for idx, sentence_obj in enumerate(sentence_objs):
        sid = sentence_obj.id
        forbidden_ids = {str(sid - 1), str(sid), str(sid + 1)}

        matched_docs = results['documents'][idx]
        matched_ids = results['ids'][idx]

        filtered_docs = []
        for doc, mid in zip(matched_docs, matched_ids):
            if mid not in forbidden_ids:
                filtered_docs.append(doc)
            if len(filtered_docs) == 3:
                break

        context_str = ' '.join(filtered_docs)
        context_objs.append(Context(context=context_str, sentence_id=sid))

    matches_session.add_all(context_objs)
    matches_session.commit()
    print(f'Verarbeitet: {end_id} / {max_id}')

corpus_session.close()
matches_session.close()
