"""Inférence ONNX Runtime : même code quel que soit le framework d'entraînement (PyTorch / sklearn)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxClassifier:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1          # petits batchs : 1 thread = latence minimale et prévisible
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(Path(path)), so, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        outs = [o.name for o in self.sess.get_outputs()]
        self.output = "probabilities" if "probabilities" in outs else outs[-1]
        self.n_features = self.sess.get_inputs()[0].shape[1]

    def predict_proba(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        return self.sess.run([self.output], {self.input: X})[0]
