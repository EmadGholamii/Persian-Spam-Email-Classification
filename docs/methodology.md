# Methods and limitations

## Original workflow

The source notebooks read `emails.csv` with `text` and `label` columns, mapping ham to 0 and spam to 1. They cleaned non-Arabic-block characters, normalized and tokenized using Hazm, removed stopwords and short tokens, removed terms appearing in more than 99% of documents, and retained vocabulary terms appearing at least twice. IDs 0 and 1 represented PAD and UNK. The sequences were truncated and padded, then split into training (70%), validation (10%) and test (20%) subsets using stratification and seed 42.

The recurrent models used trainable embeddings, one RNN/LSTM layer and a binary classification head. BiLSTM concatenated the forward and backward hidden states. CNN-LSTM used 1–3 convolutional layers with 64 channels, 3-wide filters, ReLU and max pooling before LSTM. Dropout was used after embeddings and before the classification head. AdamW used LR 0.001 and the original batches contained up to 256 samples. Binary cross-entropy with logits used positive-class weighting computed from the training set.

## Corrections for reproducibility

1. **Train-only vocabulary.** Source vocabulary and high document-frequency statistics were fitted before splitting. The revised workflow splits first, then fits these statistics exclusively on the training documents; validation and test are transform-only.
2. **Duplicate detection.** Exact raw-text duplicates with the same label are removed before splitting. Conflicting duplicate labels require correction. Near-duplicate or paraphrased emails could still overlap across splits; the data was not supplied to audit them.
3. **Length-aware recurrence.** A zero embedding for PAD is not sufficient to stop recurrent state updates. The revised RNN, LSTM and BiLSTM pack sequences using their true truncated lengths. CNN-LSTM masks padded positions before and after each max-pooling stage and tracks the resulting lengths; ceil-mode pooling retains at least one valid step for short documents. Empty token sequences use one UNK token. The last-layer state represents valid tokens, not the padded tail.
4. **Checkpoint and shapes.** The original two baselines tested final-epoch weights. Later experiments assigned a live `state_dict()` reference, not a cloned checkpoint; the minimum-loss epoch was not necessarily restored. The revised code clones tensors and restores the checkpoint selected by validation loss. Logits use `squeeze(-1)`, so one-example batches remain valid. Sample-weighted losses and accuracies are logged.
5. **Explicit tokenizer.** Hazm is available as an optional backend reproducing the source's cleaning, normalization, tokenization and stopword approach. The default `basic` backend uses Python Unicode normalization and a small explicit stopword set, avoiding Hazm's dependency stack. It differs from Hazm and is not expected to yield identical results. Hazm was not installed or tested here; use the optional environment instructions if desired.
6. **Controlled sweeps.** The original 13 hyperparameter runs have ten distinct configurations (one setting appeared twice and another three times), with different random states across consecutive training calls. New sweeps run each unique setting once, resetting the same model seed per configuration. All 13 original run records are archived separately. Compare the revised models by validation metrics, not repeated test-score tuning.

## Results interpretation

The supplied notebooks contain 20 distinct epoch histories, 19 quantified test metric sets, and 19 loss-curve PNGs. The separate error-analysis run has its own 500-epoch history and five correct/five incorrect examples, but no aggregate test metrics. It is not the same run as the two-convolution-layer result with 98.0% recorded accuracy.

The historical validation/test metrics are descriptive: vocabulary leakage, padding effects and the checkpoint reference bug limit unbiased comparison. The use of different architecture/training budgets and single runs also limits causal conclusions. The highest historical test accuracy of 98.0% (CNN-LSTM, two convolutions) is not a new experiment or a validated production accuracy. New runs evaluate each restored checkpoint once on the test split and report binary precision, recall and F1 for the spam class; select hyperparameters using validation only.

The source report hypothesized that vocabulary and message length affect error patterns. In the 10 printed examples, four of five errors are false negatives and one is a false positive, and the erroneous messages often contain many PAD tokens. This is a small, deliberately selected sample, so it cannot establish a causal or population-wide effect. The archived table retains only label pairs and counts of non-padding, unknown and padding tokens, without including email content.

Full retraining was not performed. The revised pipeline is tested on synthetic, non-personal examples. Dataset and optional Hazm execution were not verified.
