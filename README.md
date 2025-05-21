# Persian Spam Email Classification

A PyTorch natural-language processing study of Persian spam email detection using recurrent and hybrid neural networks. The project compares RNN, LSTM, bidirectional LSTM, CNN-LSTM, hyperparameter sensitivity and qualitative error analysis.

## Project overview

| Study | Original configurations |
|---|---|
| Persian text preprocessing | Cleaning, normalization, tokenization, stopwords, vocabulary and padding |
| RNN | Single recurrent layer and trainable embeddings |
| LSTM | Single LSTM layer |
| LSTM sensitivity | Sequence length 100/200/300, embedding 100/200/300, hidden state 64/128/256 and dropout 0/0.1/0.3/0.5 |
| BiLSTM | Concatenated forward and backward hidden states |
| CNN-LSTM | One, two and three 1D convolutions with max pooling |
| Error analysis | Five correct and five incorrect examples, summarized without raw email content |

The task is binary classification: **ham = 0**, **spam = 1**. AdamW and weighted binary cross-entropy with logits are used. The revised code stratifies the dataset into 70% training, 10% validation, and 20% test, fits the vocabulary on training data only, and uses length-aware recurrence to avoid treating padding as content.

## Historical results

> **Recorded outputs, not new benchmarks.** The original vocabulary used the complete dataset before splitting, recurrent layers did not mask padding, and later runs did not reliably clone the best checkpoint. The revised code addresses these problems. The original dataset was not supplied and models were not retrained on real emails.

| Recorded configuration | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| RNN baseline | 65.5% | 62.20% | 79.0% | 69.60% |
| LSTM baseline | 91.5% | 91.92% | 91.0% | 91.46% |
| LSTM, dropout 0.5 | 95.0% | 97.87% | 92.0% | 94.85% |
| BiLSTM | 97.0% | 98.96% | 95.0% | 96.94% |
| CNN-LSTM, 1 conv | 97.5% | 100.0% | 95.0% | 97.44% |
| CNN-LSTM, 2 conv | 98.0% | 98.98% | 97.0% | 97.98% |
| CNN-LSTM, 3 conv | 95.5% | 92.52% | 99.0% | 95.65% |

![Recorded model accuracy comparison](results/figures/model_comparison.png)

The two-convolution architecture had the highest recorded test accuracy, while three layers achieved higher recall with lower precision. Different training budgets, preprocessing leakage and single runs limit these comparisons.

### Hyperparameter sensitivity

![Historical LSTM hyperparameter comparisons](results/figures/hyperparameter_comparison.png)

The original sequence-length sweep reported 93.0%, 68.5% and 93.5% accuracy for 100, 200 and 300 tokens, respectively. The dropout sweep reached 95.0% at 0.5. Identical configurations were trained more than once in separate historical sweeps and gave different results; all recordings are preserved. The revised sweep runs each distinct configuration once using a reset seed.

### Recurrent architecture and CNN-LSTM

![Original baseline losses](results/figures/baseline_loss.png)

![Original CNN-LSTM loss comparison](results/figures/cnn_lstm_loss.png)

[LSTM and BiLSTM loss curves](results/figures/recurrent_loss.png) · [All original plots and results](results/README.md)

### Error analysis

![Non-padding token counts for ten historical examples](results/figures/error_analysis.png)

The five printed errors include four false negatives and one false positive. Their lengths suggest a possible padding-related artifact, but the selected ten examples cannot establish causality. Real email text and identifying information are not published; the [archived table](results/error_analysis.csv) contains label pairs and token counts only. The error-analysis notebook is a separate 500-epoch run with no aggregate accuracy printed.

## Installation and data

Python 3.10+ and a virtual environment are recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The default portable tokenizer uses Unicode normalization and a small explicit stopword set. To use the optional source-style Hazm backend, install `requirements-hazm.txt` in a compatible separate environment (Python 3.10 or 3.11 may be preferable for its dependency stack) and pass `--tokenizer hazm`. Hazm was not installed in the verification environment; the two tokenizers' outputs can differ.

Download [Persian Spam Email](https://www.kaggle.com/datasets/mohamad1dehqani/persian-spam-email) and place the UTF-8 CSV at `data/emails.csv`. It must contain `text` and `label` columns; labels must be `ham` or `spam`. See [dataset instructions](data/README.md). No data or pretrained/retrained model weights are bundled.

## Experiments

From the repository root:

```bash
python -m src.experiments preprocessing
python -m src.experiments baseline_rnn
python -m src.experiments baseline_lstm
python -m src.experiments hyperparameters
python -m src.experiments bidirectional
python -m src.experiments cnn_lstm
python -m src.experiments error_analysis
```

For a short training budget (still uses the full local data split):

```bash
python -m src.experiments baseline_lstm --epochs 2 --device cpu --batch-size 32
```

The seven [notebooks](notebooks/) display archived results or explain preprocessing without requiring the dataset. Enable their run switch to execute the revised pipeline. New runs report metrics, curves, checkpoints and aggregate preprocessing statistics in `results/runs/`; that directory, including vocabularies derived from email content, is excluded from Git. Checkpoints are selected by validation loss. Each configuration is evaluated on the test split once afterward for descriptive comparison, not for choosing hyperparameters.

## Repository layout

```text
notebooks/    Seven interactive experiment entry points
src/          Preprocessing, dataset, model, training and experiment code
data/         Dataset instructions (raw emails excluded)
docs/         Technical methodology and limitations
results/      Original outputs and regenerated historical comparisons
tests/        Verification on synthetic examples without downloading data
```

## Results archive and verification

- [Metrics](results/metrics.csv): 20 run records, 19 with aggregate test metrics.
- [Training histories](results/training_history.csv): 9,390 original epoch observations.
- [Image index](results/original_image_index.csv): all 19 source plots.
- [Methodology](docs/methodology.md): design decisions, original issues and revised protocol.

```bash
python -m src.plot_historical
python -m pytest -q
```

Tests use the default portable tokenizer and synthetic data; no real emails or optional Hazm dependency are necessary for the tests.

The original exercise and Persian report are not redistributed. The source exercise prohibits sharing student work; retain this repository privately unless public portfolio distribution is authorized.
