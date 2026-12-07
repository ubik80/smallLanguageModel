import os
import shutil
from tensorflow.keras.callbacks import Callback


class ActivationLogger(Callback):
    def __init__(self, file_name='model_.weights.h5', initial_best_loss=float('inf')):
        super().__init__()
        self.file_name = file_name
        self.best_loss = initial_best_loss

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get('loss')
        if loss is not None and loss < self.best_loss:
            print(f'\nLoss verbessert ({self.best_loss:.4f} -> {loss:.4f}), speichere Backup-Gewichte...')
            self.best_loss = loss
            if os.path.exists(self.file_name):
                try:
                    os.replace(self.file_name, self.file_name + '_backup')
                except OSError:
                    shutil.copy2(self.file_name, self.file_name + '_backup')
            self.model.save_weights(self.file_name)
