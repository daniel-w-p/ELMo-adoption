import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
import numpy as np

print("TF:", tf.__version__)
print("NumPy:", np.__version__)
print(tf.reduce_sum(np.random.randn(100, 100)))

import tensorflow_hub as hub

ELMO_HANDLE = "https://www.kaggle.com/models/google/elmo/TensorFlow1/elmo/3"

try:
    hub.load(ELMO_HANDLE)
except ValueError as exc:
    print("ELMo load failed.")
    print("Model handle:", ELMO_HANDLE)
    print("TF Hub cache:", os.environ.get("TFHUB_CACHE_DIR", os.path.join(os.environ.get("TEMP", ""), "tfhub_modules")))
    print("If the cache contains a broken download, remove the cached ELMo directory and run this script again.")
    raise exc

print("ELMo OK")
