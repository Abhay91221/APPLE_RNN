"""SimpleRNN(50, tanh) + Dense(1) forward pass in NumPy, reading weights from the .keras file.

This avoids installing TensorFlow, which keeps deployment light and Python-version independent.
"""
import io
import zipfile

import h5py
import numpy as np


class NumpyRNN:
    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            weights = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
        rnn = weights["layers/simple_rnn/cell/vars"]
        dense = weights["layers/dense/vars"]
        self.kernel, self.recurrent, self.bias = (rnn[k][()] for k in ("0", "1", "2"))
        self.out_w, self.out_b = dense["0"][()], dense["1"][()]

    def predict(self, x, verbose=0):
        """x has shape (samples, steps, 1). Returns shape (samples, 1)."""
        x = np.asarray(x, dtype="float64")
        h = np.zeros((x.shape[0], self.recurrent.shape[0]))
        for t in range(x.shape[1]):
            h = np.tanh(x[:, t] @ self.kernel + h @ self.recurrent + self.bias)
        return h @ self.out_w + self.out_b
