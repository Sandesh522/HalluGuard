# Research limitations

## What the evaluation measures

The [reported scores](../evaluation/metrics/overall_comparison.csv) measure agreement with existing labels for a supplied passage and claim. Label 0 combines contradictory evidence and insufficient evidence. A score alone cannot distinguish those cases, assess a claim against every possible source or measure the quality of retrieval.

## Source records and partitioning

The archived files contain text pairs and labels. The [three prompt templates](../generation/prompts/) are public. The exports lack source IDs, question IDs, per-row model inputs and replies, and model assignments. The training notebook documents the validation split within development. The available records do not establish how the outer test partition was selected, whether it was independent of earlier model results or whether it contains unseen documents. Treat the scores as descriptive of this particular test file.

Exact text reuse is common. For 18,289 test rows both fields occur somewhere in development, possibly in separate rows. Only 1,959 rows repeat neither string. The [overlap analysis](../evaluation/metrics/overlap_performance.csv) cannot rule out paraphrases or passages from the same document.

## Reference labels and decisions

Six distinct text pairs in development have conflicting labels. Three pairs have opposite labels across the two exports. The [paper](HalluGuard_Final_Research_Paper.pdf) also discusses a questionable supported label in test record 129. The aggregate metrics use the stored labels. They do not quantify annotator agreement.

The support score has no established probability calibration. Moving the cutoff from 0.50 to 0.42 recovers 276 additional supported pairs and accepts 541 additional unsupported pairs. The useful cutoff depends on the cost of these errors.

## Uncertainty and repeatability

The [paired intervals](../evaluation/metrics/confidence_intervals.csv) use 2,000 draws with seed 42, resampling groups of test pairs connected by a shared premise or claim. The full test set has 17,623 such groups. These intervals hold both models fixed. They exclude variation from retraining, alternative reference judgments, test selection and shifts in subject matter.

The fine-tuned weights are hosted separately. The NLI comparison recorded the moving branch `main`. A model revision pinned in the later generation notebook cannot identify the exact revision used for that earlier run.

## Generation examples

The [v2 workflow](../generation/Dataset_Generation_v2.ipynb) demonstrates retrieval, edits, screening and review on new inputs. Its prepared control reaches review with four groups. Its teaching example yields no eligible groups. Neither contains human approvals. These outcomes illustrate how screening affects coverage. They provide no estimate of generation success on new PDFs and cannot reconstruct the historical training data.
