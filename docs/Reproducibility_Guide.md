# Reproducibility guide

## Check the published numbers without a GPU

Download the repository and run the following Python code from its root. It checks six decision rules across the full test set and four [overlap groups](../evaluation/metrics/overlap_distribution.csv). Only the Python standard library is needed.

~~~python
import csv
from math import isclose
from pathlib import Path

def table(name):
    path = Path("evaluation/metrics") / name
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(r["group"], r["rule"]): r for r in csv.DictReader(stream)}

counts = table("confusion_matrices.csv")
metrics = {**table("overall_comparison.csv"), **table("overlap_performance.csv")}
assert counts.keys() == metrics.keys() and len(counts) == 30

for key, row in counts.items():
    tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
    n = tn + fp + fn + tp
    assert n == int(row["rows"]) == int(metrics[key]["rows"])
    accuracy = (tn + tp) / n
    f1 = 2 * tp / (2 * tp + fp + fn)
    f1_zero = 2 * tn / (2 * tn + fp + fn)
    for column, value in [("accuracy", accuracy), ("f1", f1), ("macro_f1", (f1 + f1_zero) / 2)]:
        assert isclose(value, float(metrics[key][column]), abs_tol=1e-12), (key, column)
    if key[0] == "Overall":
        print(key[1], format(accuracy, ".2%"), format(f1, ".2%"))
print("Verified all 30 confusion matrices.")
~~~

At a cutoff of 0.50, HalluGuard correctly classified 19,025 unsupported pairs and 9,042 supported pairs. Dividing their sum by 32,602 gives 86.09% accuracy. The calculation checks the consistency of the aggregate tables. Verifying individual predictions and the paired bootstrap requires the underlying records.

## Run the examples

Use [requirements.txt](../requirements.txt) for a local notebook environment. The version ranges describe dependencies. The original experiments used Kaggle environments.

- To score new text, follow the [showcase instructions](../README.md) and attach the [HalluGuard model](https://www.kaggle.com/models/sandeshbhandari18/halluguard-deberta-claim-verifier).
- To inspect pair construction, run [generation v2](../generation/Dataset_Generation_v2.ipynb) with `MODE = "replay"` and both input paths blank. The `control` example produces four groups of three pairs for human review. The `teaching` example produces no eligible groups. Both recordings have 22 built-in checks and no reviewer approvals. An empty final CSV is expected.

## Generate new pairs on Kaggle

1. Import the generation notebook in a private session. Select an authorized English text PDF, set `PDF_PATH`, choose a fresh `RUN_NAME` and change `MODE` to `"manual"` or `"api"`. Clear any example chunk IDs. Enable downloads for the required libraries and models.
2. In manual mode, send each question packet with its passage. Use a fresh conversation for each answer and supply only the question packet for that stage. Enter each JSON reply as requested. Retrieval uses the question alone. Submit the edit packets separately. In API mode, set the providers and model IDs and supply the corresponding keys through Kaggle Secrets. Send only material you have permission to share.
3. Save the run ZIP and `human_review.csv` privately. Have reviewers judge each shuffled pair using the [label definitions](Dataset_Description.md). Keep unresolved cases pending.
4. Switch to replay, set a new run name, point `REPLAY_PATH` to the same run ZIP and `HUMAN_REVIEW_PATH` to its completed worksheet, then rerun the notebook. Inspect `halluguard_generated_dataset.csv` and the rejection log. Only complete approved groups reach the export.

## Re-score the archived test set

This step requires the two original CSVs and the model files. The repository distributes summary results only. Check the original files before running the [evaluation notebook](../evaluation/Baseline_and_Overlap_Analysis.ipynb).

| Input | Rows | SHA-256 of the archived CSV |
|---|---:|---|
| `train_finally_lastone_new.csv` | 135,020 | `ec08b18eacc057ab9e4a102d5d6df419de9884844a0761da8ad7165799c688b7` |
| `final_test_file.csv` | 32,602 | `5cb963a15a5510e323aebce430a9ba07d36eed9ee3463f4ad5d384998360ca1b` |

1. Attach one copy of each file on Kaggle in the original row order. Select a GPU. Set `DEV_CSV`, `TEST_CSV` and `HALLUGUARD_DIR` if automatic discovery is ambiguous.
2. Attach the [v4 export](https://www.kaggle.com/models/sandeshbhandari18/halluguard-deberta-claim-verifier/transformers/deberta-v3-large-v4/1) including its tokenizer and threshold configuration. The archived `model.safetensors` SHA-256 is `35076b0c6827b18d7c5d6dfb5a0ec616d042cb1c51251b9b8de49aa7a8b4cdbd`.
3. Set `BASELINE_DIR` to a local copy of the [original NLI checkpoint](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) or allow model downloads. The archive records `main`. Record the exact revision you use for a new run.
4. Run all cells with 256 tokens per pair and a batch size of eight. The support indices are 0 for NLI and 1 for HalluGuard. Compare both at 0.50. Keep the NLI argmax and HalluGuard 0.42 results separate.
5. Compare the new [confusion counts](../evaluation/metrics/confusion_matrices.csv) and [threshold replay](../evaluation/metrics/archived_replay.csv) with the published files. Save `/kaggle/working/halluguard_evaluation.zip` privately because it includes individual predictions.

## Train a new checkpoint

Attach the same two CSVs under `/kaggle/input`, enable a GPU and make the original NLI checkpoint available. Run the [training notebook](../training/HalluGuard_Training.ipynb). Confirm a stratified split of 114,767 fitting and 20,253 validation pairs with seed 42. Keep the test export separate. Preserve the model files in `/kaggle/working/hallucination_deberta_v3_v4` together with the training log and runtime versions. Report a new training run separately from the [archived comparison](../evaluation/metrics/overall_comparison.csv).
