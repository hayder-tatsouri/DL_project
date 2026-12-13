"""Architectures PyTorch : LSTM, GRU, CNN 1D, CNN-LSTM. Entrée (B, T, F), sortie = logit (B,)."""
import torch
import torch.nn as nn


class LSTMNet(nn.Module):
    def __init__(self, n_feat, h1=64, h2=32, drop=0.3):
        super().__init__()
        self.r1 = nn.LSTM(n_feat, h1, batch_first=True)
        self.d1 = nn.Dropout(drop)
        self.r2 = nn.LSTM(h1, h2, batch_first=True)
        self.d2 = nn.Dropout(drop)
        self.fc = nn.Linear(h2, 1)

    def forward(self, x):
        o, _ = self.r1(x)
        o, _ = self.r2(self.d1(o))
        return self.fc(self.d2(o[:, -1])).squeeze(-1)


class GRUNet(nn.Module):
    def __init__(self, n_feat, h1=64, h2=32, drop=0.3):
        super().__init__()
        self.r1 = nn.GRU(n_feat, h1, batch_first=True)
        self.d1 = nn.Dropout(drop)
        self.r2 = nn.GRU(h1, h2, batch_first=True)
        self.d2 = nn.Dropout(drop)
        self.fc = nn.Linear(h2, 1)

    def forward(self, x):
        o, _ = self.r1(x)
        o, _ = self.r2(self.d1(o))
        return self.fc(self.d2(o[:, -1])).squeeze(-1)


class CNN1DNet(nn.Module):
    """Conv1D(32,k=3) -> MaxPool -> Conv1D(64,k=3) -> Global Average Pooling -> Dense(1)."""

    def __init__(self, n_feat, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_feat, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop),
        )
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.net(x.transpose(1, 2))).squeeze(-1)


class CNNLSTMNet(nn.Module):
    """Conv1D (motifs locaux) puis LSTM (dynamique temporelle)."""

    def __init__(self, n_feat, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_feat, 32, 3, padding=1), nn.ReLU())
        self.rnn = nn.LSTM(32, 32, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.rnn(z)
        return self.fc(self.drop(o[:, -1])).squeeze(-1)


DEEP_MODELS = {"LSTM": LSTMNet, "GRU": GRUNet, "CNN1D": CNN1DNet, "CNNLSTM": CNNLSTMNet}


def build_model(name: str, n_feat: int) -> nn.Module:
    return DEEP_MODELS[name](n_feat)
