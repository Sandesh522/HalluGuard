# HalluGuard methodology

The classifier receives a passage and one claim. Label 1 means that the passage supports every material assertion. Label 0 covers both a conflicting fact and missing evidence. A claim can be correct in the world and unsupported by the passage.

## Evidence construction

The workflow uses pdfplumber to extract English text from PDFs and NLTK to split it into sentences. It groups sentences from the same page into chunks of roughly 400 characters. We used ChatGPT, Gemini, Claude and DeepSeek with the same three prompt templates throughout dataset generation. The [question prompt](../generation/prompts/01_questions.txt) asks for one factual question about a source chunk. The [claim prompt](../generation/prompts/02_claims.txt) asks a model to answer from its own knowledge without access to the source.

Only the question enters retrieval. BGE-large-en-v1.5 encodes the question and chunks as normalized vectors. FAISS IndexFlatIP retrieves the four nearest chunks. Sentences are ranked by cosine similarity to the question, with a 0.05 bonus for a sentence containing digits. The [editing prompt](../generation/prompts/03_edits.txt) keeps the highest-ranked premise intact and requests one factual change in each of the next two. The intended group has one supporting premise and two unsupported alternatives. The historical exports do not preserve enough information to reconstruct each group. See the [data description](Dataset_Description.md).

## Label assignment

A claim is supported only if the supplied premise establishes every material assertion. Retrieval rank and outside knowledge cannot establish support. Training and evaluation use the labels in the CSVs unchanged. The exports do not record who or what assigned each label. See [Research limitations](Research_Limitations.md#reference-labels-and-decisions) for how this affects the interpretation of the results.

## Training and scoring

The [training notebook](../training/HalluGuard_Training.ipynb) replaces the original three-class NLI head with two outputs and fine-tunes the model using class-weighted cross-entropy. The weights use development frequencies before the validation split. The premise comes first, the claim second, with up to 256 tokens for the pair. The classifier has no question or retrieval score input.

Training uses AdamW, a learning rate of 8 × 10⁻⁶, weight decay 0.02, a cosine schedule and 860 warmup steps. The four-epoch plan accumulates eight microbatches of four per update on one device. The trainer restores the checkpoint with the highest validation support F1 under argmax. A validation sweep from 0.20 to 0.80 in steps of 0.02 selected 0.42.

For the main comparison, use the probability at entailment index 0 for the original model and support index 1 for HalluGuard. Predict 1 at or above 0.50. The secondary rules use native three-way argmax and the saved HalluGuard cutoff. The majority baseline always rejects. The lexical baseline checks whether all distinct case-folded claim words occur in the premise.

## Using the prompts for new examples

Append one JSON input to each [prompt template](../generation/prompts/). Use a fresh conversation or a separate API request for each claim. Supply only the question and its ID. Keep the source passage and retrieval results out of that request.

For new examples, record unanswered questions and skipped edits. Check each edited sentence against its original and have reviewers judge the resulting pairs without seeing ranks or expected labels. The archived evaluation uses the existing labeled pairs and does not measure retrieval recall or how often new examples pass review.
