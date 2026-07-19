# ELMo vs BERT Mini Lab

Praktyczne mini-laboratorium NLP do inspekcji embeddingów kontekstowych z użyciem **ELMo**, **BERT** oraz małego własnego **Transformera** zbudowanego w TensorFlow/Keras.

Ten projekt nie służy do trenowania nowego modelu. Jego celem jest zajrzenie do środka: sprawdzenie wejść modeli, kształtów tensorów, reprezentacji tokenów, reprezentacji zdań, podobieństwa kontekstowego, masek paddingu oraz wag attention.

English version: [README.md](README.md)

---

## Po co powstał ten projekt

Embeddingi kontekstowe są łatwe w użyciu, ale łatwo je traktować jak czarną skrzynkę.

To samo słowo może mieć różne znaczenia zależnie od kontekstu:

- "central **bank**" oznacza instytucję finansową,
- "river **bank**" oznacza brzeg rzeki.

Ten mini-lab sprawdza, jak modele kontekstowe reprezentują tę różnicę liczbowo. Skrypty wypisują rzeczywiste tensory, porównują wektory tokenów i pokazują, że wnętrze modelu da się mierzyć, a nie tylko intuicyjnie opisywać.

---

## Czego można się nauczyć

Uruchamiając skrypty, można zobaczyć:

- jak ELMo jest ładowany z TensorFlow Hub, a BERT z TensorFlow Hub/Kaggle Models,
- jakie tensory modele zwracają,
- czym różnią się embeddingi zdaniowe od tokenowych,
- dlaczego BERT potrzebuje preprocessingu i tokenizacji WordPiece,
- jak wektory tego samego słowa różnią się w różnych zdaniach,
- jak maski paddingu wpływają na self-attention,
- co zwraca minimalny blok Transformera.

---

## Struktura repozytorium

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

## Eksperymenty

### 1. Inspekcja wyjść ELMo

Plik: `src/elmo/inspect_elmo.py`

Skrypt ładuje ELMo i wypisuje dostępne sygnatury SavedModel oraz metadane tensorów wyjściowych.

Cel:

- zrozumieć dostępne wyjścia przed ich użyciem,
- sprawdzić nazwy, kształty i typy tensorów.

Uruchomienie:

```bash
python -m src.elmo.inspect_elmo
```

### 2. Embeddingi zdaniowe vs tokenowe

Plik: `src/elmo/token_vs_sentence.py`

Skrypt wykrywa tensory 2D i 3D z wyjść ELMo:

- tensory 2D zwykle reprezentują embeddingi zdaniowe lub pooled,
- tensory 3D zwykle reprezentują embeddingi tokenowe.

Uruchomienie:

```bash
python -m src.elmo.token_vs_sentence
```

Typowe kształty:

```text
poziom zdania: [batch_size, embedding_dim]
poziom tokenu: [batch_size, sequence_length, embedding_dim]
```

### 3. Demo znaczenia kontekstowego: "bank"

Plik: `src/elmo/context_demo_bank.py`

Skrypt porównuje wektor tokenu `bank` w dwóch kontekstach:

```text
The central bank raised interest rates yesterday.
A fisherman rested on the river bank at sunset.
```

Skrypt wyciąga embeddingi tokenowe i liczy cosine similarity między dwoma wektorami słowa `bank`.

Uruchomienie:

```bash
python -m src.elmo.context_demo_bank
```

Oczekiwana obserwacja:

- wektory nie są identyczne,
- cosine similarity jest mniejsze niż 1,
- model koduje kontekst, a nie tylko zapis słowa.

### 4. Inspekcja wyjść BERT

Plik: `src/bert/inspect_bert.py`

Skrypt ładuje preprocessing i encoder BERT, a następnie sprawdza:

- tokeny WordPiece i ich wektory `sequence_output`,
- kontekstowe wektory słowa `bank` w obu zdaniach,
- cosine similarity między wartościami BERT `pooled_output`,
- cosine similarity po mean poolingu tokenów treści, bez `[CLS]`, `[SEP]`
  i paddingu.

Standardowy `pooled_output` BERT jest prezentowany diagnostycznie, ale nie należy
interpretować go jako embeddingu zdania zoptymalizowanego pod podobieństwo
semantyczne.

Uruchomienie:

```bash
python -m src.bert.inspect_bert
```

Typowe kształty BERT:

```text
pooled_output:   [batch_size, 768]
sequence_output: [batch_size, sequence_length, 768]
```

### 5. Mini Transformer

Pliki:

- `src/transformer/mini_transformer.py`
- `src/transformer/inspect_transformer.py`
- `src/transformer/padding_mask_and_weights.py`

Ta część implementuje mały blok Transformera z użyciem:

- embeddingów tokenów,
- embeddingów pozycyjnych,
- `tf.keras.layers.MultiHeadAttention`,
- połączeń rezydualnych,
- layer normalization,
- warstw feed-forward,
- opcjonalnej inspekcji wag attention.

Uruchomienie:

```bash
python -m src.transformer.inspect_transformer
python -m src.transformer.padding_mask_and_weights
```

Ta część jest celowo mała. Jej celem jest edukacja: łatwiejsze obejrzenie attention i maskowania.

---

## Instalacja

Wymagania:

- Python 3.9+
- TensorFlow 2.10+
- TensorFlow Hub
- TensorFlow Text
- NumPy

Praktyczna uwaga: użyj wersji Pythona wspieranej przez wybraną wersję TensorFlow. Dla starszych setupów Windows z TensorFlow z okolic 2.10 najbezpieczniejszy jest zwykle Python 3.9-3.10.

Instalacja zależności:

```bash
pip install -r requirements.txt
```

Sprawdzenie środowiska:

```bash
python -m src.test_env
```

Uwaga: skrypty ELMo i BERT ładują modele z remote model hubs. Pierwsze uruchomienie wymaga dostępu do internetu i może potrwać dłużej, ponieważ modele muszą zostać pobrane.

Jeśli TensorFlow wypisuje ostrzeżenia CUDA typu `cudart64_110.dll not found`, zwykle oznacza to brak bibliotek GPU. Ten lab nadal może działać na CPU.

---

## Sugerowana kolejność uruchamiania

```bash
python -m src.test_env
python -m src.elmo.inspect_elmo
python -m src.elmo.token_vs_sentence
python -m src.elmo.context_demo_bank
python -m src.bert.inspect_bert
python -m src.transformer.inspect_transformer
python -m src.transformer.padding_mask_and_weights
```

Zobacz też: [RUN.md](RUN.md)

Pełne przejście krok po kroku znajduje się w
[polskim notebooku](notebooks/elmo_bert_lab.pl.ipynb) oraz
[angielskim notebooku](notebooks/elmo_bert_lab.en.ipynb).

Opcjonalne zależności zainstalujesz poleceniem
`pip install -r requirements-notebook.txt`. Następnie uruchom `jupyter lab` w
katalogu głównym repozytorium.

---

## Ograniczenia

To jest learning lab, a nie produkcyjna usługa ML.

Obecne ograniczenia:

- brak zapisanych snapshotów wyników,
- brak warstwy wizualizacji,
- brak testów jednostkowych dla zachowania numerycznego,
- inspekcja BERT jest celowo podstawowa,
- pierwsze uruchomienie wymaga pobrania modeli z sieci.

Te ograniczenia są jednocześnie dobrymi kierunkami rozwoju projektu.

---

## Możliwe kolejne usprawnienia

Potencjalne rozszerzenia:

- dodać przykładowe wyniki do `docs/results/`,
- dodać wykresy porównań cosine similarity,
- porównać więcej słów wieloznacznych,
- sprawdzić ukryte stany BERT warstwa po warstwie,
- dodać wersję notebookową do interaktywnej eksploracji,
- dodać testy wykrywania indeksów tokenów i założeń o kształtach tensorów,
- dodać screenshoty lub capture z terminala do README na GitHubie.

---

## Referencje

- ELMo: Peters et al., [Deep contextualized word representations](https://arxiv.org/abs/1802.05365), 2018.
- BERT: Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), 2018.
- TensorFlow Hub: [https://www.tensorflow.org/hub](https://www.tensorflow.org/hub)

---

## Licencja

Oryginalny kod w tym repozytorium jest objęty licencją MIT.

Modele zewnętrzne są dystrybuowane na własnych licencjach.
