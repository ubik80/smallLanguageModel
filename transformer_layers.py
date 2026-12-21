import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class PositionalEncoding(layers.Layer):
    """Addiert Positions-Embeddings zu bereits eingebetteten Token-Vektoren."""

    def __init__(self, max_len, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.pos_emb = layers.Embedding(input_dim=max_len, output_dim=embed_dim)
        self.max_len = max_len
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.pos_emb.build((self.max_len,))
        super().build(input_shape)

    def call(self, embedded_tokens):
        seq_len = tf.shape(embedded_tokens)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        scale = tf.math.sqrt(tf.cast(self.embed_dim, embedded_tokens.dtype))
        pos = tf.cast(self.pos_emb(positions), embedded_tokens.dtype)
        return (embedded_tokens * scale) + pos

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "max_len": self.max_len,
                "embed_dim": self.embed_dim,
            }
        )
        return config


class TiedOutputProjection(layers.Layer):
    """Berechnet die Output-Logits über die transponierte Matrix des geteilten Embedding-Layers."""

    def __init__(self, shared_embedding_layer, **kwargs):
        super().__init__(**kwargs)
        self.shared_embedding_layer = shared_embedding_layer

    def call(self, inputs):
        inputs_f32 = tf.cast(inputs, tf.float32)
        emb_weights = tf.cast(self.shared_embedding_layer.embeddings, tf.float32)
        return tf.matmul(inputs_f32, emb_weights, transpose_b=True)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "shared_embedding_layer": keras.layers.serialize(
                    self.shared_embedding_layer
                )
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config["shared_embedding_layer"] = keras.layers.deserialize(
            config["shared_embedding_layer"]
        )
        return cls(**config)


class TransformerEncoderBlock(layers.Layer):
    """Encoder-Block mit Pre-LayerNorm Architektur."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation="gelu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6, dtype="float32")
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6, dtype="float32")
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.att.build(input_shape, input_shape)
        self.ffn.build(input_shape)
        self.layernorm1.build(input_shape)
        self.layernorm2.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=False, mask=None):
        attn_mask = mask[:, tf.newaxis, :] if mask is not None else None

        # 1. Self-Attention (Pre-LN)
        norm1 = self.layernorm1(inputs)
        attn_output = self.att(
            norm1, norm1, attention_mask=attn_mask, training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        out1 = tf.cast(inputs, attn_output.dtype) + attn_output

        # 2. Feed-Forward (Pre-LN)
        norm2 = self.layernorm2(out1)
        ffn_output = self.ffn(norm2)
        ffn_output = self.dropout2(ffn_output, training=training)
        return tf.cast(out1, ffn_output.dtype) + ffn_output

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "ff_dim": self.ff_dim,
                "dropout": self.dropout_rate,
            }
        )
        return config


class TransformerDecoderBlock(layers.Layer):
    """Decoder-Block mit Pre-LayerNorm Architektur."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.self_att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.cross_att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation="gelu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6, dtype="float32")
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6, dtype="float32")
        self.layernorm3 = layers.LayerNormalization(epsilon=1e-6, dtype="float32")
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.dropout3 = layers.Dropout(dropout)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.self_att.build(input_shape, input_shape)
        self.cross_att.build(input_shape, input_shape)
        self.ffn.build(input_shape)
        self.layernorm1.build(input_shape)
        self.layernorm2.build(input_shape)
        self.layernorm3.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, enc_outputs, training=False, mask=None, enc_mask=None):
        # 1. Masked Self-Attention (Pre-LN)
        self_mask = mask[:, tf.newaxis, :] if mask is not None else None
        norm1 = self.layernorm1(inputs)
        attn1 = self.self_att(
            norm1,
            norm1,
            attention_mask=self_mask,
            use_causal_mask=True,
            training=training,
        )
        attn1 = self.dropout1(attn1, training=training)
        out1 = tf.cast(inputs, attn1.dtype) + attn1

        # 2. Cross-Attention (Pre-LN)
        cross_mask = enc_mask[:, tf.newaxis, :] if enc_mask is not None else None
        norm2 = self.layernorm2(out1)
        attn2 = self.cross_att(
            norm2, enc_outputs, attention_mask=cross_mask, training=training
        )
        attn2 = self.dropout2(attn2, training=training)
        out2 = tf.cast(out1, attn2.dtype) + attn2

        # 3. Feed-Forward (Pre-LN)
        norm3 = self.layernorm3(out2)
        ffn_output = self.ffn(norm3)
        ffn_output = self.dropout3(ffn_output, training=training)
        return tf.cast(out2, ffn_output.dtype) + ffn_output

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "ff_dim": self.ff_dim,
                "dropout": self.dropout_rate,
            }
        )
        return config


CUSTOM_OBJECTS = {
    "PositionalEncoding": PositionalEncoding,
    "TiedOutputProjection": TiedOutputProjection,
    "TransformerEncoderBlock": TransformerEncoderBlock,
    "TransformerDecoderBlock": TransformerDecoderBlock,
}
