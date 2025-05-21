# Original course results

All records here are extracted from the source notebooks, not newly trained models.

- `metrics.csv`: 20 run records. Nineteen have recorded test accuracy, binary precision, recall and F1. The error-analysis run has blank test metrics because none were saved.
- `training_history.csv`: all 9,390 recorded epoch rows, using the original four-decimal loss values.
- `original_image_index.csv`: exact source notebook and zero-based cell of each PNG.
- `figures/original/`: all 19 original loss plots, unchanged.
- `figures/`: six additional comparisons regenerated from the historical CSVs by `python -m src.plot_historical`.
- `error_analysis.csv`: ten examples from the separate CNN-LSTM error-analysis notebook, reduced to labels and token counts. No email text, usernames, URLs, or raw token strings are included.

Metrics are for the positive (spam) class, not macro or weighted averages. The historical two baseline models used their final weights. The later runs used mutable `state_dict()` references rather than cloned snapshots. All fitted vocabulary/document-frequency statistics used the whole dataset before splitting, and the recurrent layers processed trailing PAD steps. Treat the results as historical evidence, not reliable unbiased estimates. See [methodology](../docs/methodology.md).

New runs write only to the separate, ignored `results/runs/` directory.
