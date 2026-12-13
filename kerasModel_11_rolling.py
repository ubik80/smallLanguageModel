import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from input_generator_db_10 import DataGenerator

keras.mixed_precision.set_global_policy('mixed_float16')

with open('corpus_dicts.pkl', 'rb') as f:
    dicts = pickle.load(f)
VOCAB_SIZE = dicts['vocab_size']

MAX_ENC_LEN = 128
MAX_DEC_LEN = 48
EMBED_DIM = 512
NUM_HEADS = 8
FF_DIM = 2048
NUM_LAYERS = 4
DROPOUT = 0.1
BATCH_SIZE = 32
STEPS_PER_EPOCH = 500
EPOCHS = 1000

MODEL_PATH = "model_11.keras"
STATE_PATH = "train_state.json"


class PositionalEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=True)
        self.pos_emb = layers.Embedding(input_dim=max_len, output_dim=embed_dim)
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def call(self, x):
        seq_len = tf.shape(x)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        embedded_tokens = self.token_emb(x)
        embedded_positions = self.pos_emb(positions)
        return embedded_tokens + embedded_positions

    def compute_mask(self, inputs, mask=None):
        return self.token_emb.compute_mask(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({
            "max_len": self.max_len,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
        })
        return config


class TransformerEncoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

    def call(self, inputs, training=False, mask=None):
        attn_mask = mask[:, tf.newaxis, :] if mask is not None else None
        attn_output = self.att(inputs, inputs, attention_mask=attn_mask, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate,
        })
        return config


class TransformerDecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.self_att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.cross_att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.dropout3 = layers.Dropout(dropout)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

    def call(self, inputs, enc_outputs, training=False, mask=None, enc_mask=None):
        # Padding-Maske für den Decoder ergänzen
        self_mask = mask[:, tf.newaxis, :] if mask is not None else None
        attn1 = self.self_att(
            inputs, inputs, attention_mask=self_mask, use_causal_mask=True, training=training
        )
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(inputs + attn1)

        cross_mask = enc_mask[:, tf.newaxis, :] if enc_mask is not None else None
        attn2 = self.cross_att(out1, enc_outputs, attention_mask=cross_mask, training=training)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(out1 + attn2)

        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        return self.layernorm3(out2 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate,
        })
        return config


def build_model():
    enc_inputs = keras.Input(shape=(MAX_ENC_LEN,), dtype="int32", name="encoder_inputs")
    dec_inputs = keras.Input(shape=(MAX_DEC_LEN,), dtype="int32", name="decoder_inputs")

    enc_emb_layer = PositionalEmbedding(MAX_ENC_LEN, VOCAB_SIZE, EMBED_DIM)
    dec_emb_layer = PositionalEmbedding(MAX_DEC_LEN, VOCAB_SIZE, EMBED_DIM)

    x_enc = enc_emb_layer(enc_inputs)
    enc_mask = enc_emb_layer.compute_mask(enc_inputs)

    for _ in range(NUM_LAYERS):
        x_enc = TransformerEncoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x_enc, mask=enc_mask)

    x_dec = dec_emb_layer(dec_inputs)
    dec_mask = dec_emb_layer.compute_mask(dec_inputs)

    for _ in range(NUM_LAYERS):
        x_dec = TransformerDecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(
            x_dec, x_enc, mask=dec_mask, enc_mask=enc_mask
        )

    outputs = layers.Dense(VOCAB_SIZE, dtype="float32", name="logits")(x_dec)
    return keras.Model(inputs=[enc_inputs, dec_inputs], outputs=outputs)


def masked_accuracy(y_true, y_pred):
    mask = tf.not_equal(y_true, -100)
    y_true_clean = tf.where(mask, y_true, 0)
    preds = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    matches = tf.logical_and(tf.equal(y_true_clean, preds), mask)
    return tf.reduce_sum(tf.cast(matches, tf.float32)) / tf.maximum(tf.reduce_sum(tf.cast(mask, tf.float32)), 1.0)


if __name__ == "__main__":
    custom_objects = {
        "PositionalEmbedding": PositionalEmbedding,
        "TransformerEncoderBlock": TransformerEncoderBlock,
        "TransformerDecoderBlock": TransformerDecoderBlock,
    }

    start_epoch = 0
    if os.path.exists(MODEL_PATH):
        print(f"Vorhandenes Modell '{MODEL_PATH}' gefunden – lade Gewichte...")
        model = keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH, "r") as f:
                state = json.load(f)
                start_epoch = state.get("completed_epochs", 0)
        print(f"Setze Training ab Epoche {start_epoch + 1} fort.")
    else:
        print("Kein gespeichertes Modell gefunden – initialisiere neues Modell...")
        model = build_model()

    optimizer = keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=0.01, clipnorm=1.0)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-100)

    gen = DataGenerator(batch_size=BATCH_SIZE, max_enc_len=MAX_ENC_LEN, max_dec_len=MAX_DEC_LEN)
    data_iter = gen.generate_batches()

    @tf.function
    def train_step(enc_in, dec_in, dec_out):
        with tf.GradientTape() as tape:
            logits = model([enc_in, dec_in], training=True)
            loss = loss_fn(dec_out, logits)
            scaled_loss = optimizer.scale_loss(loss) if hasattr(optimizer, "scale_loss") else loss
        gradients = tape.gradient(scaled_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        acc = masked_accuracy(dec_out, logits)
        return loss, acc

    for epoch in range(start_epoch, EPOCHS):
        total_loss = 0.0
        total_acc = 0.0
        for step in range(STEPS_PER_EPOCH):
            (enc_b, dec_in_b), dec_out_b = next(data_iter)
            loss, acc = train_step(enc_b, dec_in_b, dec_out_b)
            total_loss += float(loss)
            total_acc += float(acc)
            if (step + 1) % 100 == 0:
                print(
                    f"Epoch {epoch+1}/{EPOCHS} | Step {step+1}/{STEPS_PER_EPOCH} | "
                    f"Loss: {total_loss/(step+1):.4f} | Acc: {total_acc/(step+1):.4f}"
                )

        model.save(MODEL_PATH)
        with open(STATE_PATH, "w") as f:
            json.dump({"completed_epochs": epoch + 1}, f)
        print(f"Modell und Trainingsstand (Epoche {epoch+1}) gespeichert.")
