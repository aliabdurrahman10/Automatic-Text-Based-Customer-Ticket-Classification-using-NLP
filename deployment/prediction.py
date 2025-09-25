# prediction.py
# Inference utilities for GC7 LSTM (3-class) model.
# Memuat model dari file lokal (prioritas .h5), atau dari HF Hub via HF_REPO_ID.

import os
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from huggingface_hub import hf_hub_download

# Urutan label HARUS sama dengan saat training
CLASS_NAMES = ["Support Core", "Customer Operations", "Product Core"]

# Prioritas: cari H5 dulu lalu .keras
MODEL_FILES = ["model_final.h5", "model_final.keras"]

_model = None


def _load_tf_model(path: str):
    """Load model tf.keras dengan dukungan TF-Hub KerasLayer."""
    return tf.keras.models.load_model(
        path, custom_objects={"KerasLayer": hub.KerasLayer}, compile=False
    )


def _load_model():
    """Cari model lokal; jika tidak ada, ambil dari Hub."""
    global _model
    if _model is not None:
        return _model

    # 1) Lokal (root Space)
    for fn in MODEL_FILES:
        if os.path.exists(fn):
            _model = _load_tf_model(fn)
            return _model

    # 2) Hub (public)
    repo_id = os.getenv("HF_REPO_ID", "aliabd10/model_final.keras")
    for fn in MODEL_FILES:
        try:
            fp = hf_hub_download(repo_id=repo_id, filename=fn, repo_type="model")
            _model = _load_tf_model(fp)
            return _model
        except Exception:
            # coba file berikutnya
            pass

    raise FileNotFoundError(
        "Model tidak ditemukan. Taruh 'model_final.h5' di root Space "
        "atau set HF_REPO_ID ke repo model yang berisi file tersebut."
    )


def predict_one(text: str) -> str:
    """Kembalikan HANYA label (tanpa skor)."""
    mdl = _load_model()

    x = tf.constant([text], dtype=tf.string)
    probs = mdl.predict(x, verbose=0)
    probs = np.squeeze(np.asarray(probs, dtype=np.float32))

    # Jika output berupa logits, ubah ke probabilitas
    s = float(np.sum(probs))
    if not np.isfinite(s) or s < 0.999 or s > 1.001:
        probs = tf.nn.softmax(probs).numpy()

    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx]