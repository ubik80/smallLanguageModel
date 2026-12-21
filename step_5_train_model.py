import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from constants import (
    BATCH_SIZE,
    CLIPNORM,
    DROPOUT,
    EMBED_DIM,
    EPOCHS,
    FF_DIM,
    IGNORE_CLASS_ID,
    LEARNING_RATE,
    MAX_DEC_LEN,
    MAX_ENC_LEN,
    MODEL_PATH,
    NUM_HEADS,
    NUM_LAYERS,
    STATE_PATH,
    STEPS_PER_EPOCH,
    WEIGHT_DECAY,
)
from input_generator_db_10 import DataGenerator
from text_utils import load_vocab
from transformer_layers import (
    CUSTOM_OBJECTS,
    PositionalEncoding,
    TiedOutputProjection,
    TransformerDecoderBlock,
    TransformerEncoderBlock,
)

keras.mixed_precision.set_global_policy("mixed_bfloat16")

_, _, VOCAB_SIZE = load_vocab()


def build_model():
    enc_inputs = keras.Input(shape=(MAX_ENC_LEN,), dtype="int32", name="encoder_inputs")
    dec_inputs = keras.Input(shape=(MAX_DEC_LEN,), dtype="int32", name="decoder_inputs")

    shared_token_emb = layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBED_DIM,
        mask_zero=True,
        name="shared_token_embedding",
    )

    enc_pos_enc = PositionalEncoding(MAX_ENC_LEN, EMBED_DIM, name="enc_pos_encoding")
    dec_pos_enc = PositionalEncoding(MAX_DEC_LEN, EMBED_DIM, name="dec_pos_encoding")

    enc_tok = shared_token_emb(enc_inputs)
    enc_mask = shared_token_emb.compute_mask(enc_inputs)
    x_enc = enc_pos_enc(enc_tok)

    for layer_index in range(NUM_LAYERS):
        encoder_block = TransformerEncoderBlock(
            EMBED_DIM,
            NUM_HEADS,
            FF_DIM,
            DROPOUT,
            name=f"enc_block_{layer_index}",
        )
        x_enc = encoder_block(x_enc, mask=enc_mask)

    # Abschließende LayerNorm für Pre-LN Encoder-Ausgabe
    x_enc = layers.LayerNormalization(epsilon=1e-6, name="enc_final_norm", dtype="float32")(x_enc)

    dec_tok = shared_token_emb(dec_inputs)
    dec_mask = shared_token_emb.compute_mask(dec_inputs)
    x_dec = dec_pos_enc(dec_tok)

    for layer_index in range(NUM_LAYERS):
        decoder_block = TransformerDecoderBlock(
            EMBED_DIM,
            NUM_HEADS,
            FF_DIM,
            DROPOUT,
            name=f"dec_block_{layer_index}",
        )
        x_dec = decoder_block(x_dec, x_enc, mask=dec_mask, enc_mask=enc_mask)

    # Abschließende LayerNorm vor der Projektion auf das Vokabular
    x_dec = layers.LayerNormalization(epsilon=1e-6, name="dec_final_norm", dtype="float32")(x_dec)

    outputs = TiedOutputProjection(shared_token_emb, name="logits")(x_dec)
    return keras.Model(inputs=[enc_inputs, dec_inputs], outputs=outputs)


def masked_accuracy(y_true, y_pred):
    mask = tf.not_equal(y_true, IGNORE_CLASS_ID)
    y_true_clean = tf.where(mask, y_true, 0)
    preds = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    matches = tf.logical_and(tf.equal(y_true_clean, preds), mask)
    return tf.reduce_sum(tf.cast(matches, tf.float32)) / tf.maximum(
        tf.reduce_sum(tf.cast(mask, tf.float32)), 1.0
    )


if __name__ == "__main__":
    start_epoch = 0
    if os.path.exists(MODEL_PATH):
        print(f"Vorhandenes Modell '{MODEL_PATH}' gefunden – lade Gewichte...")
        model = keras.models.load_model(
            MODEL_PATH, custom_objects=CUSTOM_OBJECTS, compile=False
        )
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH, "r") as f:
                state = json.load(f)
                start_epoch = state.get("completed_epochs", 0)
        print(f"Setze Training ab Epoche {start_epoch + 1} fort.")
    else:
        print("Kein gespeichertes Modell gefunden – initialisiere neues Modell...")
        model = build_model()
        model.summary()

    optimizer = keras.optimizers.AdamW(
        learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, clipnorm=CLIPNORM
    )
    loss_fn = keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, ignore_class=IGNORE_CLASS_ID
    )

    gen = DataGenerator(
        batch_size=BATCH_SIZE, max_enc_len=MAX_ENC_LEN, max_dec_len=MAX_DEC_LEN
    )
    data_iter = gen.generate_batches()

    @tf.function
    def train_step(enc_in, dec_in, dec_out):
        with tf.GradientTape() as tape:
            logits = model([enc_in, dec_in], training=True)
            loss = loss_fn(dec_out, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        acc = masked_accuracy(dec_out, logits)
        return loss, acc

    for epoch in range(start_epoch, EPOCHS):
        total_loss = 0.0
        total_acc = 0.0
        for step in range(STEPS_PER_EPOCH):
            (enc_b, dec_in_b), dec_out_b = next(data_iter)
            loss, acc = train_step(enc_b, dec_in_b, dec_out_b)

            if tf.math.is_nan(loss) or tf.math.is_inf(loss):
                print(
                    f"WARNUNG: NaN/Inf Loss in Epoch {epoch + 1}, Step {step + 1} – breche Training ab, um Modell nicht zu überschreiben!")
                raise SystemExit(1)

            total_loss += float(loss)
            total_acc += float(acc)
            if (step + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | Step {step + 1}/{STEPS_PER_EPOCH} | "
                    f"Loss: {total_loss / (step + 1):.4f} | Acc: {total_acc / (step + 1):.4f}"
                )

        model.save(MODEL_PATH)
        with open(STATE_PATH, "w") as f:
            json.dump({"completed_epochs": epoch + 1}, f)
        print(f"Modell und Trainingsstand (Epoche {epoch + 1}) gespeichert.")
