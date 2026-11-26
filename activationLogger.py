import keras
import os


class Activation_logger(keras.callbacks.Callback):
    def __init__(self, keras_model=None, file_name='model.weights.h5'):
        self.keras_model = keras_model
        self.max_categorical_accuracy = 0.0
        self.file_name = file_name

    def on_epoch_end(self, epoch, logs=None):
        if logs:
            if logs.get('categorical_accuracy') > self.max_categorical_accuracy:
                self.max_categorical_accuracy = logs.get('categorical_accuracy')
                if os.path.isfile(self.file_name): os.rename(self.file_name, self.file_name + '.backup')
                self.keras_model.save_weights(self.file_name, overwrite=True)


if __name__ == '__main__':
    pass