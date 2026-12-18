# Image retrieval using global features (topic 2.1)

Given a query image, return the K most similar images from a database.

![The demo app: a red toy car as the query and its 10 nearest images](results/app.png)

## Results

Best distance for each feature, on the harder `angle` split (see Evaluation):

| Feature | Distance | P@1 | P@5 | P@10 | Time per query |
|---|---|---|---|---|---|
| **HSV color histogram** | chi-square | **0.988** | **0.983** | **0.975** | 12 ms |
| Combined | cosine | 0.962 | 0.903 | 0.840 | 64 ms |
| LBP | chi-square | 0.882 | 0.797 | 0.726 | 12 ms |
| HOG | chi-square | 0.851 | 0.769 | 0.696 | 114 ms |

Time is the median of 100 queries (feature extraction and search over 5400
images) on an Intel i7-12700H CPU.

Color works best because it barely changes when an object rotates. It fails on
different objects with the same colors:

![Failed queries: correct results have a green border, wrong ones a red border](results/failures_angle.png)

COIL-100 has plain dark backgrounds, so expect lower scores on everyday photos.

## Run

```
python -m pip install -r requirements.txt
python dataset.py                     # download COIL-100 once (125 MB)
python -m streamlit run app.py        # demo
python evaluate.py                    # rebuild all results (10-15 minutes)
```

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Download and load COIL-100, split into queries and database |
| `features.py` | Color histogram, HOG, LBP, combined |
| `retrieval.py` | Feature storage (`.npy`), distances, search |
| `evaluate.py` | P@1, P@5, P@10 and query time |
| `ablation.py` | Compare alternative parameters |
| `measure_time.py` | Time per query |
| `app.py` | Streamlit demo |
| `results/` | `results.csv` and example pictures |

After changing `features.py`, run `evaluate.py` to refresh the stored features.

## Evaluation

Each split has 1800 queries and 5400 database images (18 and 54 per object).

- `random`: query views are chosen at random, so near-identical neighboring
  views are usually in the database.
- `angle`: queries are views 0-85 degrees and the database is 90-355 degrees.
  This is the harder and more realistic test.

A result is correct if it shows the same object as the query.

## Extra checks

```
python ablation.py        # alternative parameters (about 3 minutes)
python measure_time.py    # time per query (about 1 minute, close other programs)
```

Results: `results/ablation.csv` and `results/time.csv`.

## Dataset

[COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php),
downloaded by `dataset.py` and not included in this repository.

S. A. Nene, S. K. Nayar and H. Murase, "Columbia Object Image Library
(COIL-100)", Technical Report CUCS-006-96, Columbia University, 1996.
