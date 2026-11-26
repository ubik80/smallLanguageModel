import os.path

from keras.layers import Input, Dense, Flatten, MultiHeadAttention, Normalization, Add, Dropout
from keras.models import Model
from keras.optimizers import Adam
from keras_hub.layers import TokenAndPositionEmbedding
from activationLogger import Activation_logger
from input_generator_db_10 import Train_Data_Generator


if __name__ == '__main__':
    weights_file_name = 'model_10_.weights.h5'
    model_file_name = 'model_10.keras'
    sentence_db_name = 'corpus'
    context_db_name = 'chroma_matches'

    batch_size = 100
    batches_per_epoch = 50
    epochs = 50000

    input_length_floating = 72
    input_length_fixed = input_length_floating
    embedding_length = 128
    num_of_attention_heads = 12
    key_value_dim = embedding_length * 6
    dense_length = 1024 * 12

    dropout_rate = 0.05

    gen = Train_Data_Generator(input_length=input_length_floating, batch_size=batch_size, batches_per_epoch=batches_per_epoch, corpus_db_name=sentence_db_name, context_db_name=context_db_name)
    vocab_size = gen.get_vocab_size()

    ###################### fixed
    input_fixed = Input(shape=(input_length_fixed,))
    embedding_fixed = TokenAndPositionEmbedding(vocabulary_size=vocab_size, sequence_length=input_length_floating, embedding_dim=embedding_length)(input_fixed)
    dropout_fixed = Dropout(rate = dropout_rate)(embedding_fixed)
    embedding_norm_fixed = Normalization()(dropout_fixed)

    attention_fixed = MultiHeadAttention(num_heads=num_of_attention_heads, key_dim=key_value_dim, value_dim=key_value_dim)(query=embedding_norm_fixed, key=embedding_norm_fixed, value=embedding_norm_fixed)
    attention_norm_fixed = Normalization()(attention_fixed)

    dense_relu_fixed = Dense(units=key_value_dim, activation='relu')(attention_norm_fixed)
    dense_linear_fixed = Dense(units=embedding_length, activation='relu')(dense_relu_fixed)
    dense_add_fixed = Add()([dense_linear_fixed, embedding_norm_fixed])
    dense_norm_fixed = Normalization()(dense_add_fixed)
    ############################

    ###################### floating
    input_floating = Input(shape=(input_length_floating,))
    embedding_floating = TokenAndPositionEmbedding(vocabulary_size=vocab_size+1, sequence_length=input_length_floating, embedding_dim=embedding_length)(input_floating)
    dropout_floating = Dropout(rate = dropout_rate)(embedding_floating)
    embedding_norm_floating = Normalization()(dropout_floating)

    attention_floating = MultiHeadAttention(num_heads=num_of_attention_heads, key_dim=key_value_dim, value_dim=key_value_dim)(query=embedding_norm_floating, key=embedding_norm_floating, value=embedding_norm_floating)
    attention_norm_floating = Normalization()(attention_floating)

    dense_relu_floating = Dense(units=key_value_dim, activation='relu')(attention_norm_floating)
    dense_linear_floating = Dense(units=embedding_length, activation='relu')(dense_relu_floating)
    dense_add_floating = Add()([dense_linear_floating, embedding_norm_floating])
    dense_norm_floating = Normalization()(dense_add_floating)
    ############################

    ###################### cross
    attention_cross = MultiHeadAttention(num_heads=num_of_attention_heads, key_dim=key_value_dim, value_dim=key_value_dim)(query=dense_norm_floating, key=dense_norm_fixed, value=dense_norm_fixed)
    attention_norm_cross = Normalization()(attention_cross)

    dense_relu_cross = Dense(units=key_value_dim, activation='relu')(attention_norm_cross)
    dense_linear_cross = Dense(units=embedding_length, activation='relu')(dense_relu_cross)
    dense_add_cross = Add()([dense_linear_cross, dense_norm_floating])
    dense_norm_cross = Normalization()(dense_add_cross)
    ############################

    ###################### cross
    #attention_cross_2 = MultiHeadAttention(num_heads=num_of_attention_heads, key_dim=key_value_dim, value_dim=key_value_dim)(query=dense_norm_cross, key=dense_norm_fixed, value=dense_norm_fixed)
    attention_cross_2 = MultiHeadAttention(num_heads=num_of_attention_heads, key_dim=key_value_dim, value_dim=key_value_dim)(query=dense_norm_cross, key=dense_norm_cross, value=dense_norm_cross)
    attention_norm_cross_2 = Normalization()(attention_cross_2)

    dense_relu_cross_2 = Dense(units=key_value_dim, activation='relu')(attention_norm_cross_2)
    dense_linear_cross_2 = Dense(units=embedding_length, activation='relu')(dense_relu_cross_2)
    dense_add_cross_2 = Add()([dense_linear_cross_2, dense_norm_cross])
    dense_norm_cross_2 = Normalization()(dense_add_cross_2)
    ############################

    attention_flat_z = Flatten()(dense_norm_cross_2)
    dense_relu_z = Dense(units=dense_length, activation='relu')(attention_flat_z)

    softmax = Dense(units=vocab_size, activation='softmax')(dense_relu_z)

    model = Model(inputs=[input_fixed, input_floating], outputs=softmax)
    optimizer = Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    model.summary()

    if os.path.isfile(weights_file_name): model.load_weights(weights_file_name)
    model.save(model_file_name)

    model.fit(
        x=gen,
        steps_per_epoch=batches_per_epoch,
        epochs=epochs,
        validation_steps=0,
        callbacks=[Activation_logger(model, weights_file_name),]
    )

    model.save(model_file_name)





