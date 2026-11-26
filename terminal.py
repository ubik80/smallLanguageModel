import os
import pickle
import numpy as np
import tiktoken as ttk
import re
from database_read_write import get_chroma_collection

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import keras

with open('tkn_to_idx.dat', 'rb') as fp:
    tkn_to_idx = pickle.load(fp)
    tkn_to_idx['CLS'] = len(tkn_to_idx)

with open('idx_to_tkn.dat', 'rb') as fp:
    idx_to_tkn= pickle.load(fp)
    idx_to_tkn[len(idx_to_tkn)] = ' CLS '

model = keras.models.load_model('model_10.keras')
encoding = ttk.get_encoding('p50k_base')
input_length = model.input_shape[1][1]

chroma_collection = get_chroma_collection('sentences','sentences')

def input_txt_to_idx(input_txt):
    text = input_txt.replace('\n', ' ')
    text = re.sub('\\s+', ' ', text)
    text = re.sub('’', '\'', text)
    text = re.sub('“', '\"', text)
    text = re.sub('”', '\"', text)
    input_enc = encoding.encode(text)
    input_tkn = [encoding.decode([enc]) for enc in input_enc]
    input_idx = [tkn_to_idx[tkn] for tkn in input_tkn if tkn in tkn_to_idx]
    if len(input_idx) > input_length:
        input_idx = input_idx[-input_length:]
    return input_idx

def load_context(input_txt):
    context = chroma_collection.query(query_texts=[input_txt,], n_results=3)
    documents = context['documents'][0]
    context = ' '.join([document.strip() for document in documents]).strip()
    context_enc = encoding.encode(context)
    context_tkn = [encoding.decode([enc]) for enc in context_enc]
    context_idx = [tkn_to_idx[tkn] for tkn in context_tkn if tkn in tkn_to_idx]
    if len(context_idx) > input_length:
        context_idx = context_idx[-input_length:]
    return context_idx

def sampling(prediction):
    prediction = prediction[0]
    prediction = prediction / np.sum(prediction)
    sorted_idx = (-prediction).argsort()
    return sorted_idx[0]
    cutoff_idx = []
    sum = 0.0
    for idx in sorted_idx:
        if prediction[idx] < 0.1 and len(cutoff_idx) >= 5 or sum > 0.9: break
        cutoff_idx.append(idx)
        sum += prediction[idx]
    probs = [prediction[idx] for idx in cutoff_idx]
    probs = probs / np.sum(probs)
    selected_idx = np.random.choice(a=cutoff_idx, p=probs)
    return selected_idx

user_input = ''
if __name__ == '__main__':
    while True:
        print('Ask me something!:')
        #user_input = input().strip()
        user_input = "once there was a little girl, she had a cat and a dog, she loved her pets. one day the cat was sick.".strip()
        if user_input.lower().strip() == 'exit': quit()

        input_line_user = input_txt_to_idx(user_input.lower())
        input_line_context = load_context(user_input.lower())
        input_line_context = input_line_context[:(input_length-len(input_line_user)-1)] if len(input_line_user) + 1 < input_length else []
        input_line = input_line_context + [10000] * (input_length-len(input_line_user)-len(input_line_context)) + input_line_user

        #print(''.join([idx_to_tkn[idx] for idx in input_line]))

        output = []
        sentence_counter = 0
        output_line = []
        for _ in range(200):
            if len(output_line) > input_length:
                output_line = output_line[:-input_length]
            input_floating_cls = [10000] * (input_length - len(output_line)) + output_line
            prediction = model.predict([np.array([input_line, ]), np.array([input_floating_cls, ])], verbose=False)
            predicted_idx = sampling(prediction)
            output_line.append(predicted_idx)
            output.append(idx_to_tkn[predicted_idx])
            if output[-1].strip() in ('.', '?', '!'):
                sentence_counter += 1
            if sentence_counter > 1: break
        output = ''.join(output)
        print(output)
        break


