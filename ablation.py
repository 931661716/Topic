"""Check the parameter choices: change one setting at a time (angle split).

Results go to results/ablation.csv. All settings use chi-square, except the
weighted combination, which uses the cosine distance.
"""
import csv
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from dataset import ROOT, load, query_mask
from retrieval import get_features, search

KS = (1, 5, 10)


def precision(feats, labels, mask, distance="chi2"):
    queries, db = np.flatnonzero(mask), np.flatnonzero(~mask)
    base = feats[db]
    if distance == "cosine":  # vectors of equal length: one matrix product
        ranked = np.argsort(-(feats[queries] @ base.T), axis=1, kind="stable")[:, :10]
    else:
        with ThreadPoolExecutor(8) as pool:
            ranked = np.array(list(pool.map(
                lambda q: search(feats[q], base, 10, distance)[0], queries)))
    correct = labels[db][ranked] == labels[queries][:, None]
    return [correct[:, :k].mean() for k in KS]


def histogram(img, bins, hsv=True):
    if hsv:
        img, top = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), 180
    else:
        top = 256
    h = cv2.calcHist([img], [0, 1, 2], None, list(bins), [0, top, 0, 256, 0, 256])
    return (h / h.sum()).ravel()


def hog(img, size):
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size, size),
                      interpolation=cv2.INTER_AREA)
    return cv2.HOGDescriptor((size, size), (16, 16), (8, 8), (8, 8), 9).compute(gray).ravel()


def lbp(img, points, radius):
    codes = local_binary_pattern(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                 points, radius, method="uniform")
    return np.bincount(codes.astype(int).ravel(), minlength=points + 2) / codes.size


def main():
    images, labels, angles = load()
    mask = query_mask(labels, angles, "angle")
    rows = []

    def report(group, setting, dims, p):
        rows.append([group, setting, dims, *(f"{v:.4f}" for v in p)])
        print(f"{group:10}{setting:28}{dims:6}" + "".join(f"{v:8.4f}" for v in p), flush=True)

    def test(group, setting, function):
        with ThreadPoolExecutor(8) as pool:
            feats = np.stack(list(pool.map(function, images))).astype(np.float32)
        report(group, setting, feats.shape[1], precision(feats, labels, mask))

    for bins in ((8, 2, 2), (8, 4, 4), (16, 4, 4), (32, 4, 4), (16, 8, 8)):
        test("color", "HSV " + "x".join(map(str, bins)), lambda i: histogram(i, bins))
    test("color", "BGR 6x6x6", lambda i: histogram(i, (6, 6, 6), hsv=False))
    for size in (32, 64):
        test("hog", f"{size}x{size}", lambda i: hog(i, size))
    test("lbp", "P=8 R=1", lambda i: lbp(i, 8, 1))
    test("lbp", "P=24 R=3", lambda i: lbp(i, 24, 3))

    unit = []
    for name in ("color", "hog", "lbp"):
        f = get_features(images, name)
        unit.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    for w in ((1, 1, 1), (2, 1, 1), (4, 1, 1), (2, 1, 2), (1, 0, 1), (1, 1, 0)):
        feats = np.hstack([u * np.sqrt(x) for u, x in zip(unit, w) if x])
        report("combined", "color:hog:lbp " + ":".join(map(str, w)), feats.shape[1],
               precision(feats, labels, mask, "cosine"))

    color = get_features(images, "color")
    runs = np.array([precision(color, labels, query_mask(labels, angles, "random", s))
                     for s in range(5)])
    report("seeds", "random split, mean of 5", 256, runs.mean(axis=0))
    report("seeds", "random split, std of 5", 256, runs.std(axis=0))

    with open(ROOT / "results" / "ablation.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "setting", "dimensions", *(f"P@{k}" for k in KS)])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
