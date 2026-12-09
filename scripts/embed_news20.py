"""Real text embeddings for the real-data experiment.

Downloads the 20 Newsgroups corpus (scikit-learn), strips headers, footers and
quotes, drops near-empty posts, and embeds every post with the sentence model
all-MiniLM-L6-v2 (384-d, unit length).  Output: data/real/news20_minilm.npz
with X (float32), y (newsgroup id) and the group names.

    python scripts/embed_news20.py
"""
import os

import numpy as np
from sklearn.datasets import fetch_20newsgroups

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "real", "news20_minilm.npz")

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    keep = [i for i, t in enumerate(d.data) if len(t.split()) >= 5]
    texts = [" ".join(d.data[i].split()) for i in keep]
    y = np.asarray(d.target)[keep]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    X = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True,
                     convert_to_numpy=True).astype(np.float32)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X=X, y=y, names=np.array(d.target_names))
    print(OUT, X.shape)
