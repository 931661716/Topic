"""Measure P@1, P@5, P@10 and query time for every feature and distance.

Precision@K = (results showing the same object as the query) / K,
averaged over all queries. Tables and example pictures go to results/.
"""
import csv
import time

import cv2
import numpy as np

from dataset import ROOT, load, query_mask
from features import FEATURES, extract
from retrieval import DISTANCES, get_features, search

KS = (1, 5, 10)
OUT = ROOT / "results"


def save_examples(images, labels, queries, database, ranked, path):
    """One row per query: query, then top 10 (green = correct, red = wrong)."""
    def tile(i, bgr):
        return cv2.copyMakeBorder(images[i], 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=bgr)

    rows = []
    for q, result in zip(queries, ranked):
        tiles = [tile(q, (255, 255, 255))]
        for i in database[result]:
            tiles.append(tile(i, (0, 170, 0) if labels[i] == labels[q] else (0, 0, 220)))
        rows.append(np.hstack(tiles))
    # imencode + tofile also works when the path has non-ASCII characters
    cv2.imencode(".png", np.vstack(rows))[1].tofile(path)


def main():
    OUT.mkdir(exist_ok=True)
    images, labels, angles = load()
    print(f"{len(images)} images, {len(np.unique(labels))} objects")

    feats, extract_ms = {}, {}
    for name in FEATURES:
        feats[name] = get_features(images, name, rebuild=True)
        start = time.perf_counter()
        for img in images[::36]:
            extract(img, name)
        extract_ms[name] = (time.perf_counter() - start) * 1000 / len(images[::36])

    rows = []
    for split in ("random", "angle"):
        mask = query_mask(labels, angles, split)
        queries, database = np.flatnonzero(mask), np.flatnonzero(~mask)
        print(f"\nSplit '{split}': {len(queries)} queries, {len(database)} database images")
        print(f"{'feature':10}{'distance':11}" + "".join(f"{'P@' + str(k):>8}" for k in KS)
              + f"{'extract ms':>12}{'search ms':>11}")
        best = None
        for name in FEATURES:
            db = feats[name][database]
            for distance in DISTANCES:
                start = time.perf_counter()
                ranked = np.array([search(feats[name][q], db, max(KS), distance)[0]
                                   for q in queries])
                search_ms = (time.perf_counter() - start) * 1000 / len(queries)
                correct = labels[database][ranked] == labels[queries][:, None]
                p = [correct[:, :k].mean() for k in KS]
                print(f"{name:10}{distance:11}" + "".join(f"{v:8.3f}" for v in p)
                      + f"{extract_ms[name]:12.2f}{search_ms:11.2f}", flush=True)
                rows.append([split, name, feats[name].shape[1], distance,
                             *(f"{v:.4f}" for v in p),
                             f"{extract_ms[name]:.2f}", f"{search_ms:.2f}"])
                if best is None or p[-1] > best[0]:
                    best = (p[-1], name, distance, ranked, correct)

        _, name, distance, ranked, correct = best
        print(f"Best P@10: {name} + {distance}")
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(len(queries), 6, replace=False))
        save_examples(images, labels, queries[pick], database, ranked[pick],
                      OUT / f"examples_{split}.png")
        # worst queries, at most one per object
        order = np.argsort(correct.sum(axis=1), kind="stable")
        _, first = np.unique(labels[queries[order]], return_index=True)
        worst = order[np.sort(first)[:6]]
        save_examples(images, labels, queries[worst], database, ranked[worst],
                      OUT / f"failures_{split}.png")

    with open(OUT / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "feature", "dimensions", "distance",
                         *(f"P@{k}" for k in KS), "extract_ms", "search_ms"])
        writer.writerows(rows)
    print("\nSaved tables and pictures to", OUT)


if __name__ == "__main__":
    main()
