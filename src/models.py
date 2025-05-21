"""Length-aware RNN, LSTM, bidirectional LSTM and CNN-LSTM."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def mask_sequence(values, lengths):
    """Zero positions outside true sequence lengths for [batch, channels, time]."""
    mask = torch.arange(values.size(-1), device=values.device)[None, :] < lengths[:, None]
    return values.masked_fill(~mask[:, None, :], 0)


class SpamClassifier(nn.Module):
    def __init__(self, vocab_size, spec):
        super().__init__()
        if spec.architecture not in ("rnn", "lstm", "bilstm", "cnn_lstm"):
            raise ValueError("Unsupported architecture")
        if spec.architecture == "cnn_lstm" and not 1 <= spec.conv_layers <= 3:
            raise ValueError("CNN-LSTM requires 1–3 convolutional layers")
        self.architecture = spec.architecture
        self.embedding = nn.Embedding(vocab_size, spec.embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(spec.dropout)
        features = spec.embedding_dim
        self.convolutions = nn.ModuleList()
        if spec.architecture == "cnn_lstm":
            for _ in range(spec.conv_layers):
                self.convolutions.append(nn.Sequential(nn.Conv1d(features, 64, 3, padding=1),
                                                       nn.ReLU(), nn.MaxPool1d(2, 2, ceil_mode=True)))
                features = 64
        if spec.architecture == "rnn":
            self.recurrent = nn.RNN(features, spec.hidden_dim, batch_first=True)
        else:
            self.recurrent = nn.LSTM(features, spec.hidden_dim, batch_first=True,
                                     bidirectional=spec.architecture == "bilstm")
        self.fc = nn.Linear(spec.hidden_dim * (2 if spec.architecture == "bilstm" else 1), 1)

    def forward(self, tokens, lengths):
        lengths = lengths.to(tokens.device, dtype=torch.long)
        if tokens.ndim != 2 or lengths.shape != (tokens.size(0),):
            raise ValueError("Expected tokens [batch, time] and one length per sample")
        if (lengths < 1).any() or (lengths > tokens.size(1)).any():
            raise ValueError("Invalid sequence length")
        values = self.dropout(self.embedding(tokens))
        if self.convolutions:
            values = mask_sequence(values.transpose(1, 2), lengths)
            for block in self.convolutions:
                values = block[1](block[0](values))
                values = mask_sequence(values, lengths)
                values = block[2](values)
                lengths = (lengths + 1) // 2
                values = mask_sequence(values, lengths)
            values = values.transpose(1, 2)
        packed = pack_padded_sequence(values, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.recurrent(packed)
        hidden = state[0] if isinstance(state, tuple) else state
        summary = torch.cat((hidden[-2], hidden[-1]), dim=1) if self.architecture == "bilstm" else hidden[-1]
        return self.fc(self.dropout(summary)).squeeze(-1)
