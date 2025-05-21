# Dataset setup

The original course project used the [Persian Spam Email dataset on Kaggle](https://www.kaggle.com/datasets/mohamad1dehqani/persian-spam-email).

1. Download the dataset from its original source and review its terms before use.
2. Locate the CSV named `emails.csv` (or rename the appropriate CSV).
3. Place it in this directory as `data/emails.csv`. The loader expects UTF-8/UTF-8-BOM encoding and two columns, `text` and `label`, with labels `ham` and `spam`.
4. Run `python -m src.experiments preprocessing` from the repository root to obtain aggregate preprocessing statistics.

The original emails.csv was not supplied with the project files. It is not bundled, and the historical data contents, sizes and labels have not been independently rechecked. The revised pipeline removes exact duplicate raw texts with consistent labels before splitting. If duplicate emails have conflicting labels, it asks for local dataset correction instead of assigning an arbitrary label.

The repository does not redistribute emails, raw examples, learned vocabularies, or checkpoints. Generated artifacts under `results/runs/` are ignored by Git because they may contain training-derived vocabulary.
