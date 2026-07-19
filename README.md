# ELMo vs BERT Mini Lab

Hands-on NLP mini-lab for inspecting contextual word embeddings with **ELMo**, **BERT**, and a small custom **Transformer** built with TensorFlow/Keras.

This project is not about training a new model. It is about opening the black box: checking model inputs, tensor shapes, token-level outputs, sentence-level representations, contextual similarity, padding masks, and attention weights.

Polish version: [README.pl.md](README.pl.md)

---

## Why This Project Exists

Contextual embeddings are easy to use and easy to misunderstand.

The same word can have different meanings depending on context:

- "central **bank**" means a financial institution,
- "river **bank**" means land near water.

This lab inspects how contextual models represent that difference numerically. It prints real tensor outputs, compares token vectors, and shows how model internals can be measured instead of treated as magic.

---

## What You Can Learn

By running the scripts you can inspect:

- how ELMo is loaded from TensorFlow Hub and BERT from TensorFlow Hub/Kaggle Models,
- what tensors they expose,
- the difference between sentence-level and token-level embeddings,
- why BERT needs preprocessing and WordPiece tokenization,
- how contextual vectors for the same word differ across sentences,
- how padding masks affect self-attention,
- what a minimal Transformer block returns.

---

## Repository Structure

```text
.
├── notebooks/
│   ├── elmo_bert_lab.en.ipynb
│   └── elmo_bert_lab.pl.ipynb
├── src/
│   ├── bert/
│   │   └── inspect_bert.py
│   ├── elmo/
│   │   ├── context_demo_bank.py
│   │   ├── inspect_elmo.py
│   │   └── token_vs_sentence.py
│   ├── transformer/
│   │   ├── inspect_transformer.py
│   │   ├── mini_transformer.py
│   │   └── padding_mask_and_weights.py
│   └── test_env.py
├── requirements.txt
├── requirements-notebook.txt
├── RUN.md
├── README.md
├── README.pl.md
├── PORTFOLIO_CASE_STUDY.md
└── PORTFOLIO_CASE_STUDY.pl.md
```

---

## Experiments

### 1. ELMo output inspection

File: `src/elmo/inspect_elmo.py`

Loads ELMo and prints available SavedModel signatures and output tensor metadata.

Goal:

- understand available outputs before using them,
- inspect tensor names, shapes, and dtypes.

Run:

```bash
python -m src.elmo.inspect_elmo
```

### 2. Sentence vs token embeddings

File: `src/elmo/token_vs_sentence.py`

Detects 2D and 3D tensors from ELMo outputs:

- 2D tensors usually represent sentence-level or pooled embeddings,
- 3D tensors usually represent token-level embeddings.

Run:

```bash
python -m src.elmo.token_vs_sentence
```

Typical shapes:

```text
sentence-level: [batch_size, embedding_dim]
token-level:    [batch_size, sequence_length, embedding_dim]
```

### 3. Contextual meaning demo: "bank"

File: `src/elmo/context_demo_bank.py`

Compares the token vector for `bank` in two contexts:

```text
The central bank raised interest rates yesterday.
A fisherman rested on the river bank at sunset.
```

The script extracts token-level embeddings and computes cosine similarity between the two `bank` vectors.

Run:

```bash
python -m src.elmo.context_demo_bank
```

Expected observation:

- the vectors are not identical,
- cosine similarity is lower than 1,
- the model encodes context, not only the spelling of the token.

### 4. BERT output inspection

File: `src/bert/inspect_bert.py`

Loads BERT preprocessing and encoder models, then inspects:

- WordPiece tokens and their `sequence_output` vectors,
- the contextual vectors of `bank` in both sentences,
- cosine similarity between BERT `pooled_output` values,
- cosine similarity after mean pooling content tokens without `[CLS]`, `[SEP]`,
  and padding.

The standard BERT `pooled_output` is reported for inspection, but it should not
be interpreted as a sentence embedding optimized for semantic similarity.

Run:

```bash
python -m src.bert.inspect_bert
```

Typical BERT shapes:

```text
pooled_output:   [batch_size, 768]
sequence_output: [batch_size, sequence_length, 768]
```

### 5. Mini Transformer

Files:

- `src/transformer/mini_transformer.py`
- `src/transformer/inspect_transformer.py`
- `src/transformer/padding_mask_and_weights.py`

This part implements a small Transformer block using:

- token embeddings,
- positional embeddings,
- `tf.keras.layers.MultiHeadAttention`,
- residual connections,
- layer normalization,
- feed-forward layers,
- optional attention score inspection.

Run:

```bash
python -m src.transformer.inspect_transformer
python -m src.transformer.padding_mask_and_weights
```

This is intentionally small. Its purpose is educational: make attention and masking easier to inspect.

---

## Installation

Requirements:

- Python 3.9+
- TensorFlow 2.10+
- TensorFlow Hub
- TensorFlow Text
- NumPy

Practical note: use a Python version supported by your TensorFlow build. For older TensorFlow 2.10-era Windows setups, Python 3.9-3.10 is usually the safest choice.

Install dependencies:

```bash
pip install -r requirements.txt
```

Check the environment:

```bash
python -m src.test_env
```

Note: the ELMo and BERT scripts load models from remote model hubs. The first run requires internet access and may take longer because the models need to be downloaded.

If TensorFlow prints CUDA warnings such as `cudart64_110.dll not found`, it usually means GPU libraries are not installed. The lab can still run on CPU.

---

## Suggested Run Order

```bash
python -m src.test_env
python -m src.elmo.inspect_elmo
python -m src.elmo.token_vs_sentence
python -m src.elmo.context_demo_bank
python -m src.bert.inspect_bert
python -m src.transformer.inspect_transformer
python -m src.transformer.padding_mask_and_weights
```

See also: [RUN.md](RUN.md)

For a guided walkthrough, open
[the English notebook](notebooks/elmo_bert_lab.en.ipynb) or
[the Polish notebook](notebooks/elmo_bert_lab.pl.ipynb).

Install its optional dependencies with
`pip install -r requirements-notebook.txt`, then run `jupyter lab` from the
repository root.

---

## Limitations

This is a learning lab, not a production ML service.

Current limitations:

- no automated result snapshots,
- no visualization layer yet,
- no unit tests around numeric behavior,
- BERT inspection is intentionally basic,
- remote model downloads are required on first run.

These limitations are also good next-step opportunities.

---

## Next Improvements

Potential extensions:

- add saved example outputs in `docs/results/`,
- add charts for cosine similarity comparisons,
- compare more ambiguous words,
- inspect BERT layer-wise hidden states,
- add a notebook version for interactive exploration,
- add tests for token index detection and tensor shape assumptions,
- add screenshots or terminal captures for the GitHub README.

---

## References

- ELMo: Peters et al., [Deep contextualized word representations](https://arxiv.org/abs/1802.05365), 2018.
- BERT: Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), 2018.
- TensorFlow Hub: [https://www.tensorflow.org/hub](https://www.tensorflow.org/hub)

---

## License

The original code in this repository is licensed under the MIT License.

External models are distributed under their respective licenses.
