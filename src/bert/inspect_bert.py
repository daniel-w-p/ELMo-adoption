import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text  # Registers tokenizer ops used by the SavedModel.
import numpy as np

# two models from TF-Hub:
#    - preprocess (tokenizer + input formatting)
#    - encoder (BERT-Base Uncased)

PREPROCESS_MODEL = "https://www.kaggle.com/models/tensorflow/bert/TensorFlow2/en-uncased-preprocess/3"
BERT_MODEL = "https://kaggle.com/models/tensorflow/bert/TensorFlow2/en-uncased-l-12-h-768-a-12/3"


def cosine(a, b, eps=1e-9):
    a = a / (np.linalg.norm(a) + eps)
    b = b / (np.linalg.norm(b) + eps)
    return float(np.dot(a, b))


def load_vocabulary(model_handle):
    model_dir = hub.resolve(model_handle)
    vocabulary_path = os.path.join(model_dir, "assets", "vocab.txt")
    with tf.io.gfile.GFile(vocabulary_path) as vocabulary_file:
        return [line.rstrip("\n") for line in vocabulary_file]


def mean_pool_content_tokens(sequence_output, input_word_ids, input_mask, vocabulary):
    content_mask = input_mask.astype(bool)
    for special_token in ("[PAD]", "[CLS]", "[SEP]"):
        content_mask &= input_word_ids != vocabulary.index(special_token)

    weights = content_mask[..., np.newaxis].astype(np.float32)
    token_counts = np.maximum(weights.sum(axis=1), 1.0)
    return (sequence_output * weights).sum(axis=1) / token_counts


def main():
    # preprocessing + encoder
    preprocess = hub.load(PREPROCESS_MODEL)
    encoder = hub.load(BERT_MODEL)
    vocabulary = load_vocabulary(PREPROCESS_MODEL)

    sentences = [
        "The central bank raised interest rates yesterday.",
        "Fisherman rested on the river bank at sunset."
    ]

    bert_input = preprocess(sentences)
    print("Preprocessing keys:", list(bert_input.keys()))
    for key, value in bert_input.items():
        print(f"{key} shape:", value.shape)

    bert_output = encoder(bert_input)
    print("Output keys:", list(bert_output.keys()))

    pooled = bert_output["pooled_output"].numpy()
    print("\nPooled output shape:", pooled.shape)
    print("Pooled vector for first sentence (first 8 dims):", pooled[0][:8])

    sequence_output = bert_output["sequence_output"].numpy()
    input_word_ids = bert_input["input_word_ids"].numpy()
    input_mask = bert_input["input_mask"].numpy()
    print("\nSequence output shape:", sequence_output.shape)

    bank_vectors = []
    for i, sent in enumerate(sentences):
        print(f"\nSentence {i}: '{sent}'")
        print("WordPiece token vectors (first 8 dimensions):")

        bank_positions = []
        for position, (token_id, is_active) in enumerate(
            zip(input_word_ids[i], input_mask[i])
        ):
            if not is_active:
                continue

            token = vocabulary[token_id]
            vector = sequence_output[i, position]
            print(f"  position {position:2d} {token:>12} vec[:8]:", vector[:8])
            if token == "bank":
                bank_positions.append(position)

        if len(bank_positions) != 1:
            raise ValueError(
                f"Expected exactly one 'bank' token in sentence {i}, "
                f"found {len(bank_positions)}."
            )

        bank_position = bank_positions[0]
        bank_vectors.append(sequence_output[i, bank_position])
        print(f"'bank' position in packed sequence: {bank_position}")

    pooled_similarity = cosine(pooled[0], pooled[1])
    print("\nCosine similarity of BERT pooled outputs:", pooled_similarity)

    bank_similarity = cosine(bank_vectors[0], bank_vectors[1])
    print("Cosine similarity of contextual 'bank' token vectors:", bank_similarity)

    mean_pooled = mean_pool_content_tokens(
        sequence_output,
        input_word_ids,
        input_mask,
        vocabulary,
    )
    mean_pooled_similarity = cosine(mean_pooled[0], mean_pooled[1])
    print(
        "Cosine similarity after mean pooling content tokens:",
        mean_pooled_similarity,
    )


if __name__ == "__main__":
    main()
