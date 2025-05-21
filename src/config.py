"""Experiment settings from the original coursework."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    run_id: str
    architecture: str = "lstm"
    max_len: int = 100
    embedding_dim: int = 100
    hidden_dim: int = 128
    dropout: float = 0.0
    conv_layers: int = 0
    epochs: int = 500
    learning_rate: float = 0.001


RNN_BASELINE = Experiment("rnn_baseline", "rnn", 300, 300, epochs=200)
LSTM_BASELINE = Experiment("lstm_baseline", "lstm", 300, 300, epochs=190)
CNN_BEST = Experiment("cnn_lstm_error_analysis", "cnn_lstm", 300, 100, dropout=0.5, conv_layers=2)

# Thirteen historical runs include repeated settings in different sweeps.
# The revised sweep trains each of the ten distinct settings once with a fixed seed.
EXPERIMENTS = {
    "baseline_rnn": (RNN_BASELINE,),
    "baseline_lstm": (LSTM_BASELINE,),
    "hyperparameters": (
        Experiment("sequence_100", max_len=100, embedding_dim=200),
        Experiment("sequence_200", max_len=200, embedding_dim=200),
        Experiment("sequence_300", max_len=300, embedding_dim=200),
        Experiment("embedding_100"),
        Experiment("embedding_300", embedding_dim=300),
        Experiment("hidden_64", hidden_dim=64),
        Experiment("hidden_256", hidden_dim=256),
        Experiment("dropout_0p1", dropout=0.1),
        Experiment("dropout_0p3", dropout=0.3),
        Experiment("dropout_0p5", dropout=0.5),
    ),
    "bidirectional": (Experiment("bilstm", "bilstm", dropout=0.5),),
    "cnn_lstm": tuple(Experiment(f"cnn_lstm_{n}", "cnn_lstm", 300, 100,
                                 dropout=0.5, conv_layers=n) for n in (1, 2, 3)),
    "error_analysis": (CNN_BEST,),
}
GROUPS = ("preprocessing", *EXPERIMENTS)
