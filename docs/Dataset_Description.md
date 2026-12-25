# Dataset description

The archived comparison evaluates support for an individual claim given one passage. Each historical CSV record contains three fields in stored order.

| Column | Meaning |
|---|---|
| claim | The assertion being checked |
| premise | The passage used as evidence |
| label | 1 if every material assertion is supported, 0 if contradicted or insufficiently supported |

The model reads the premise before the claim. The newer generation notebook exports premise, claim and label in that order. Select fields by name.

## Reference labels

| Partition | Pairs | Label 0 | Label 1 |
|---|---:|---:|---:|
| Development | 135,020 | 87,773 | 47,247 |
| Test | 32,602 | 21,350 | 11,252 |
| Total | 167,622 | 109,123 | 58,499 |

The development file was split by label using a 15% validation fraction and seed 42. Fitting used 114,767 rows, including 40,160 positives. Validation used 20,253 rows, including 7,087 positives. These subsets are already counted in the development total.

## Provenance and availability

The [paper](HalluGuard_Final_Research_Paper.pdf) describes textbook material, government reports and scientific publications. The archived rows lack document IDs, source URLs, question IDs, model assignments and edit histories. Their distribution differs from the intended one-positive, two-negative groups. Adjacent rows cannot be treated as reconstructed groups.

The public [six hand-written examples](../examples/sample_pairs.csv) illustrate the decision rule. The two original CSVs and per-row research predictions are not distributed here. Reproducing training or rescoring requires access to the authorized original exports. The [aggregate results](../evaluation/metrics/) can be inspected without those inputs.

## Exact reuse

The comparison checks each text field separately against the full development export, including validation. It preserves case and whitespace. In the both-seen group, each text may occur in a different development record. The [distribution table](../evaluation/metrics/overlap_distribution.csv) contains all four group sizes and positive rates. See [limitations](Research_Limitations.md) for label conflicts and the interpretation of reuse.
