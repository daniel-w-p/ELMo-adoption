# Run Guide

Quick command reference for the ELMo vs BERT Mini Lab.

Polish note: ten plik jest skróconą instrukcją uruchomienia. Pełny opis po
polsku znajduje się w [README.pl.md](README.pl.md).

## 1. Install dependencies

Run all commands from the repository root:

```bash
pip install -r requirements.txt
```

## 2. Check environment

```bash
python -m src.test_env
```

## 3. Run ELMo experiments

Inspect available ELMo outputs:

```bash
python -m src.elmo.inspect_elmo
```

Compare sentence-level and token-level embeddings:

```bash
python -m src.elmo.token_vs_sentence
```

Run the contextual meaning demo for the word `bank`:

```bash
python -m src.elmo.context_demo_bank
```

## 4. Run BERT inspection

```bash
python -m src.bert.inspect_bert
```

## 5. Run mini Transformer experiments

Inspect output vectors:

```bash
python -m src.transformer.inspect_transformer
```

Inspect padding masks and attention weights:

```bash
python -m src.transformer.padding_mask_and_weights
```

## Suggested full sequence

```bash
python -m src.test_env
python -m src.elmo.inspect_elmo
python -m src.elmo.token_vs_sentence
python -m src.elmo.context_demo_bank
python -m src.bert.inspect_bert
python -m src.transformer.inspect_transformer
python -m src.transformer.padding_mask_and_weights
```

## Guided notebooks

- English: [notebooks/elmo_bert_lab.en.ipynb](notebooks/elmo_bert_lab.en.ipynb)
- Polski: [notebooks/elmo_bert_lab.pl.ipynb](notebooks/elmo_bert_lab.pl.ipynb)

Install the optional notebook environment, then start Jupyter from the
repository root and open the selected notebook:

```bash
pip install -r requirements-notebook.txt
jupyter lab
```

The notebooks execute the same modules listed above, in the same order.

ELMo and BERT models are downloaded on first use, so the first run requires
internet access.
