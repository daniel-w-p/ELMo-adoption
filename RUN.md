# Run Guide

Quick command reference for the ELMo vs BERT Mini Lab.

Polish note: ten plik jest skróconą instrukcją uruchomienia. Pełny opis po polsku znajduje się w [README.pl.md](README.pl.md).

---

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Check environment

```bash
python test_env.py
```

## 3. Run ELMo experiments

Inspect available ELMo outputs:

```bash
python elmo/inspect_elmo.py
```

Compare sentence-level and token-level embeddings:

```bash
python elmo/token_vs_sentence.py
```

Run contextual meaning demo for the word `bank`:

```bash
python elmo/context_demo_bank.py
```

## 4. Run BERT inspection

```bash
python bert/inspect_bert.py
```

## 5. Run mini Transformer experiments

Inspect output vectors:

```bash
python transformer/inspect_transformer.py
```

Inspect padding masks and attention weights:

```bash
python transformer/padding_mask_and_weights.py
```

---

## Suggested full sequence

```bash
python test_env.py
python elmo/inspect_elmo.py
python elmo/token_vs_sentence.py
python elmo/context_demo_bank.py
python bert/inspect_bert.py
python transformer/inspect_transformer.py
python transformer/padding_mask_and_weights.py
```

Note: ELMo and BERT models are downloaded on first use, so the first run requires internet access.
