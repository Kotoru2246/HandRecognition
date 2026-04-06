#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf
import os
import zipfile
import tempfile
import h5py


class PointHistoryClassifier(object):
    def __init__(
        self,
        model_path=os.path.join(os.path.dirname(__file__), 'point_history_classifier.keras'),
        score_th=0.5,
        invalid_value=0,
    ):
        # Rebuild model architecture to avoid Keras 2/3 deserialization issues
        TIME_STEPS = 16
        DIMENSION = 42
        NUM_CLASSES = 5

        self.model = tf.keras.models.Sequential([
            tf.keras.layers.Input(shape=(TIME_STEPS * DIMENSION,)),
            tf.keras.layers.Reshape((TIME_STEPS, DIMENSION)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(10, activation='relu'),
            tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
        ])

        # Extract weights from .keras zip and load via h5py
        with zipfile.ZipFile(model_path, 'r') as z:
            with tempfile.TemporaryDirectory() as tmp:
                z.extract('model.weights.h5', tmp)
                h5_path = os.path.join(tmp, 'model.weights.h5')
                with h5py.File(h5_path, 'r') as f:
                    dep = '_layer_checkpoint_dependencies'
                    weights = [
                        np.array(f[dep + '\\lstm\\cell/vars/0']),   # kernel
                        np.array(f[dep + '\\lstm\\cell/vars/1']),   # recurrent_kernel
                        np.array(f[dep + '\\lstm\\cell/vars/2']),   # bias
                        np.array(f[dep + '\\dense/vars/0']),        # dense kernel
                        np.array(f[dep + '\\dense/vars/1']),        # dense bias
                        np.array(f[dep + '\\dense_2/vars/0']),      # dense_2 kernel
                        np.array(f[dep + '\\dense_2/vars/1']),      # dense_2 bias
                    ]
                    self.model.set_weights(weights)

        self.score_th = score_th
        self.invalid_value = invalid_value

    def __call__(
        self,
        point_history,
    ):
        result = self.model(
            np.array([point_history], dtype=np.float32), training=False)
        result = result.numpy()

        result_index = np.argmax(np.squeeze(result))

        if np.squeeze(result)[result_index] < self.score_th:
            result_index = self.invalid_value

        return result_index
