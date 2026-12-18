"""Feature storage (.npy files) and exhaustive nearest-neighbor search."""
import numpy as np

from dataset import ROOT
from features import extract

INDEX_DIR = ROOT / "data" / "index"


def get_features(images, name, rebuild=False):
    """Features of all images, computed once and then loaded from disk."""
    path = INDEX_DIR / f"{name}.npy"
    if path.exists() and not rebuild:
        return np.load(path)
    feats = np.stack([extract(img, name) for img in images])
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def euclidean(q, db):
    return np.sqrt(((db - q) ** 2).sum(axis=1))


def cosine(q, db):
    norms = np.linalg.norm(db, axis=1) * np.linalg.norm(q)
    return 1 - db @ q / (norms + 1e-10)


def chi2(q, db):
    return 0.5 * ((db - q) ** 2 / (db + q + 1e-10)).sum(axis=1)


DISTANCES = {"euclidean": euclidean, "cosine": cosine, "chi2": chi2}


def search(q, db, k, distance):
    """Return (positions, distances) of the k nearest rows, nearest first."""
    d = DISTANCES[distance](q, db)
    top = np.argpartition(d, k - 1)[:k]
    top = top[np.argsort(d[top])]
    return top, d[top]
