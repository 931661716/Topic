"""Time one query at a time: feature extraction + search (angle split).

Run it with nothing else open. Results go to results/time.csv.
"""
import csv
import time

import numpy as np

from dataset import ROOT, load, query_mask
from features import FEATURES, extract
from retrieval import DISTANCES, get_features, search

N = 100


def main():
    images, labels, angles = load()
    mask = query_mask(labels, angles, "angle")
    queries = np.random.default_rng(0).choice(np.flatnonzero(mask), N, replace=False)
    rows = []
    print(f"median of {N} queries, {(~mask).sum()} database images")
    for name in FEATURES:
        db = get_features(images, name)[~mask]
        for distance in DISTANCES:
            extract(images[0], name)  # warm-up
            search(db[0], db, 10, distance)
            t = np.empty((N, 2))
            for n, q in enumerate(queries):
                start = time.perf_counter()
                vector = extract(images[q], name)
                middle = time.perf_counter()
                search(vector, db, 10, distance)
                t[n] = middle - start, time.perf_counter() - middle
            e, s = np.median(t, axis=0) * 1000
            total = np.median(t.sum(axis=1)) * 1000
            rows.append([name, distance, f"{e:.2f}", f"{s:.2f}", f"{total:.2f}"])
            print(f"{name:10}{distance:11}{e:8.2f}{s:8.2f}{total:8.2f}", flush=True)
    with open(ROOT / "results" / "time.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "distance", "extract_ms", "search_ms", "total_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
