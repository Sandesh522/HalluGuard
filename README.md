# HalluGuard

HalluGuard checks whether a source passage supports an LLM-generated claim. A fine-tuned DeBERTa-v3 Large cross-encoder reads the passage and the claim together, then returns a verdict and a support score.

[Try on Kaggle](https://www.kaggle.com/code/sandeshbhandari18/halluguard-model-showcase) · [Demo notebook](demo/HalluGuard_Model_Showcase.ipynb) · [Kaggle model](https://www.kaggle.com/models/sandeshbhandari18/halluguard-deberta-claim-verifier) · [Sample pairs](examples/sample_pairs.csv) · [Research paper](docs/HalluGuard_Final_Research_Paper.pdf)

## Try an example

Use the same passage for both claims and change only the year.

| Source passage | Claim | Expected judgment |
| --- | --- | --- |
| Napoleon was defeated at Waterloo in 1815. | Napoleon was defeated at Waterloo in 1815. | Supported |
| Napoleon was defeated at Waterloo in 1815. | Napoleon was defeated at Waterloo in 1820. | Unsupported |

The notebook runs six examples, displays expected and predicted judgments side by side, and lets you enter a passage and claim of your own.

### Run on Kaggle

1. Open the [Kaggle showcase](https://www.kaggle.com/code/sandeshbhandari18/halluguard-model-showcase), sign in, and choose **Copy & Edit** to run your own copy. You can also import the [GitHub notebook](demo/HalluGuard_Model_Showcase.ipynb) into Kaggle.
2. Check **Input** for the attached model. If it is missing, use **Add Input → Models** to attach [HalluGuard DeBERTa Claim Verifier](https://www.kaggle.com/models/sandeshbhandari18/halluguard-deberta-claim-verifier).
3. Run the setup cell, then run the sample table or edit the custom passage and claim. Keep `EXPORT_MODEL = False` for ordinary testing.

### Run locally

With Python and Jupyter, install the notebook dependencies and start Jupyter from the repository root.

```shell
python -m pip install -r requirements.txt
python -m notebook demo/HalluGuard_Model_Showcase.ipynb
```

Download the trained files from the [HalluGuard model page on Kaggle](https://www.kaggle.com/models/sandeshbhandari18/halluguard-deberta-claim-verifier) and set `MODEL_DIR` in the setup cell to the directory containing `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `threshold_config.json`. The notebook uses a CUDA GPU when available and falls back to CPU.

## How it works

1. Tokenize the source passage first and the claim second, with a 256-token limit for the pair.
2. Run the pair through the two-label DeBERTa-v3 Large checkpoint.
3. Return **Supported** when the support score reaches the cutoff in the saved model config. The archived export uses **0.42**. **Unsupported** covers both contradiction and insufficient evidence.

## Recorded evaluation

On the same **32,602 test pairs**, HalluGuard reached **86.09% accuracy** and **79.95% support F1** at a cutoff of 0.50. The original three-class DeBERTa checkpoint reached 76.05% and 49.12% using its entailment probability at the same cutoff.

| Decision rule | Accuracy | Support precision | Support recall | Support F1 |
|---|---:|---:|---:|---:|
| Majority | 65.49% | 0.00% | 0.00% | 0.00% |
| Lexical containment | 67.77% | 84.19% | 8.14% | 14.85% |
| Original DeBERTa NLI at 0.50 | 76.05% | 92.08% | 33.50% | 49.12% |
| Original DeBERTa NLI, native argmax | 76.08% | 91.98% | 33.62% | 49.24% |
| HalluGuard at 0.50 | 86.09% | 79.55% | 80.36% | 79.95% |
| HalluGuard at 0.42 | 85.28% | 76.48% | 82.81% | 79.52% |

The gain was **10.04 percentage points in accuracy** and **30.83 points in support F1**. HalluGuard detected 5,273 more supported pairs in aggregate but accepted 2,001 more unsupported pairs. The net difference was 3,272 additional correct classifications. Support precision fell from 92.08% to 79.55%.

The demo uses the validation-selected cutoff of 0.42. Lowering the cutoff from 0.50 recovered another 276 supports and added 541 false acceptances. These scores measure agreement with archived pair labels. Neither decision threshold estimates whether an answer is true outside the supplied evidence.

[Overall metrics](evaluation/metrics/overall_comparison.csv) · [Confusion counts](evaluation/metrics/confusion_matrices.csv) · [Paired intervals](evaluation/metrics/confidence_intervals.csv) · [Threshold replay](evaluation/metrics/archived_replay.csv)

### How much text was reused?

The two exports contain 167,622 labeled pairs, including 135,020 development pairs. Of the test pairs, 18,289 reuse both text fields somewhere in development. Only 1,959 reuse neither field. These are exact string comparisons. The source documents may overlap even when neither string recurs.

![Accuracy at a common cutoff by exact text reuse](evaluation/figures/overlap_accuracy.png)

[Group sizes](evaluation/metrics/overlap_distribution.csv) · [Subgroup metrics](evaluation/metrics/overlap_performance.csv) · [All figures](evaluation/figures/)

## Run the workflow

| Task | Start here | Required inputs |
|---|---|---|
| Score a claim | [Model showcase](demo/HalluGuard_Model_Showcase.ipynb) | Fine-tuned model on Kaggle or a local copy |
| Inspect PDF generation | [Generation notebook v2](generation/Dataset_Generation_v2.ipynb) and [prompts](generation/prompts/) | Built-in teaching examples run offline. Fresh runs require a text PDF and model access. |
| Fit a binary verifier | [Training notebook](training/HalluGuard_Training.ipynb) | Original development and test files, the base model and a GPU |
| Compare checkpoints and measure overlap | [Evaluation notebook](evaluation/Baseline_and_Overlap_Analysis.ipynb) | Original ordered exports and both checkpoints |

The public release includes six hand-written [example pairs](examples/sample_pairs.csv), aggregate results and the [research paper](docs/HalluGuard_Final_Research_Paper.pdf). The original development and test exports, individual research predictions and reviewer records are excluded. The [three prompt templates](generation/prompts/) used throughout dataset generation cover questions, independent claims and premise edits. The notebook uses the same templates. The archived CSVs lack the source and retrieval records needed to recreate each pair.

## Research documentation

- [Methodology](docs/Methodology.md) explains the classifier, retrieval, generation prompts and review process.
- [Dataset description](docs/Dataset_Description.md) gives counts, label definitions and data availability.
- [Reproducibility guide](docs/Reproducibility_Guide.md) distinguishes public checks from experiments that need additional inputs.
- [Research limitations](docs/Research_Limitations.md) discusses reference labels, source overlap and uncertainty.

## Model provenance

HalluGuard starts from [Moritz Laurer's DeBERTa-v3 Large NLI checkpoint](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) and fine-tunes it for binary evidence support. The [paper](docs/HalluGuard_Final_Research_Paper.pdf) contains the experimental configuration and references.
