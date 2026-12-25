# HalluGuard methodology

The classifier receives a passage and one claim. Label 1 means that the passage supports every material assertion. Label 0 covers both a conflicting fact and missing evidence. A claim can be correct in the world and unsupported by the passage.

## Evidence construction

The [paper](HalluGuard_Final_Research_Paper.pdf) describes English PDF extraction with pdfplumber, NLTK sentence segmentation and page-local chunks of roughly 400 characters. We used ChatGPT, Gemini, Claude and DeepSeek with the same three prompt templates throughout dataset generation. The [question prompt](../generation/prompts/01_questions.txt) asks for one factual question about a source chunk. The [claim prompt](../generation/prompts/02_claims.txt) asks a model to answer from its own knowledge without access to the source.

Only the question enters retrieval. BGE-large-en-v1.5 encodes the question and chunks as normalized vectors. FAISS IndexFlatIP retrieves the four nearest chunks. Sentences are ranked by cosine similarity to the question, with a 0.05 bonus for a sentence containing digits. The [editing prompt](../generation/prompts/03_edits.txt) keeps the highest-ranked premise intact and requests one factual change in each of the next two. The intended group has one supporting premise and two unsupported alternatives. The historical exports do not preserve enough information to reconstruct each group. See the [data description](Dataset_Description.md).

## Label assignment

Section IV-C of the [paper](HalluGuard_Final_Research_Paper.pdf) defines support using only the supplied premise. Retrieval rank and outside knowledge cannot establish support. Training and evaluation use the labels in the CSVs unchanged. The exports do not record who or what assigned each label. Section VI-G explains how this affects the interpretation of the results.

## Training and scoring

The [training notebook](../training/HalluGuard_Training.ipynb) replaces the original three-class NLI head with two outputs and fine-tunes the model using class-weighted cross-entropy. The weights use development frequencies before the validation split. The premise comes first, the claim second, with up to 256 tokens for the pair. The classifier has no question or retrieval score input.

Training uses AdamW, a learning rate of 8 × 10⁻⁶, weight decay 0.02, a cosine schedule and 860 warmup steps. The four-epoch plan accumulates eight microbatches of four per update on one device. The trainer restores the checkpoint with the highest validation support F1 under argmax. A validation sweep from 0.20 to 0.80 in steps of 0.02 selected 0.42.

For the main comparison, use the probability at entailment index 0 for the original model and support index 1 for HalluGuard. Predict 1 at or above 0.50. The secondary rules use native three-way argmax and the saved HalluGuard cutoff. The majority baseline always rejects. The lexical baseline checks whether all distinct case-folded claim words occur in the premise.

## Screening and review in the generation notebook

The [generation notebook](../generation/Dataset_Generation_v2.ipynb) appends a JSON input to each of the three templates. It also includes checks for new runs. A new API request or clean manual conversation isolates each answer. Retain null answers and skipped edits in the run log.

The notebook rejects malformed changes and duplicate pairs. A separate DeBERTa NLI classifier checks the original premises against the claim, the edited sentences against the claim and each source against its edit. By default each original must support the claim at 0.80 or higher. Both edits must contradict their sources and receive negative verdicts against the claim at 0.75 or higher. Strict mode requires contradictions against the claim as well.

Human reviewers judge the shuffled pairs without seeing predicted labels or ranks. Only complete, approved triples enter the final export. These screening values are design choices for the later notebook. The archived evaluation starts from the existing labeled pairs and does not measure retrieval recall or the performance of the new filters.
