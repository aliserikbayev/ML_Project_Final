"""Short-sequence CPU LSTM with the same predict_proba interface as tree models."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import SENSORS
from .features import WINDOW


class SequenceClassifier:
    def __init__(self, epochs=8, hidden=32):
        self.epochs = epochs
        self.hidden = hidden
        self.scaler = StandardScaler()

    def prepare(self, data):
        # Flat input = sensor-major readings followed by their observation masks.
        x = self.scaler.transform(data).astype(np.float32)
        x = x.reshape(len(x), 2 * len(SENSORS), WINDOW).transpose(0, 2, 1)
        return torch.from_numpy(x.copy())

    def logits(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])

    def fit(self, data, labels):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.classes_, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        self.scaler.fit(data)
        inputs = self.prepare(data)
        targets = torch.as_tensor(ids, dtype=torch.long)
        self.lstm = nn.LSTM(inputs.shape[-1], self.hidden, batch_first=True)
        self.head = nn.Linear(self.hidden, len(self.classes_))
        weights = torch.as_tensor(np.sqrt(len(ids) / counts), dtype=torch.float32)
        loss = nn.CrossEntropyLoss(weight=weights)
        params = list(self.lstm.parameters()) + list(self.head.parameters())
        optimizer = torch.optim.Adam(params, lr=0.003)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(ids)).split(256):
                optimizer.zero_grad()
                error = loss(self.logits(inputs[batch]), targets[batch])
                error.backward()
                optimizer.step()
        self.lstm.eval()
        self.head.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, data):
        parts = [self.logits(part).softmax(dim=1) for part in self.prepare(data).split(2048)]
        return torch.cat(parts).numpy()
