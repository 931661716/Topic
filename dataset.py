"""COIL-100: 100 objects, each photographed every 5 degrees (72 views).

Images are read directly from the zip, so nothing has to be extracted.
Run `python dataset.py` once to download it (about 125 MB).
"""
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "data" / "coil-100.zip"
URL = ("https://www.cs.columbia.edu/CAVE/databases/"
       "SLAM_coil-20_coil-100/coil-100/coil-100.zip")
NAME = re.compile(r"obj(\d+)__(\d+)\.png$")


def download():
    if ZIP_PATH.exists():
        print("Already downloaded:", ZIP_PATH)
        return
    ZIP_PATH.parent.mkdir(exist_ok=True)
    print("Downloading COIL-100 (about 125 MB)...")
    part = ZIP_PATH.with_suffix(".part")
    urllib.request.urlretrieve(URL, part)
    part.replace(ZIP_PATH)
    print("Saved to", ZIP_PATH)


def decode(data):
    """Bytes of an image file -> BGR array (None if it is not an image)."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def load():
    """Return (images, labels, angles), sorted by object and then angle."""
    if not ZIP_PATH.exists():
        raise SystemExit("Dataset not found. Run: python dataset.py")
    items = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in z.namelist():
            match = NAME.search(name)
            if match:
                items.append((int(match[1]), int(match[2]), name))
        items.sort()
        images = np.stack([decode(z.read(name)) for _, _, name in items])
    labels = np.array([i[0] for i in items])
    angles = np.array([i[1] for i in items])
    return images, labels, angles


def query_mask(labels, angles, split, seed=0):
    """True = query image, False = database image.

    Both splits use 18 queries and 54 database images per object:
      random : 18 random views. Easy, because a view only 5 degrees away is
               usually in the database.
      angle  : views 0-85 degrees. Harder, because that whole side of the
               object is missing from the database.
    """
    if split == "angle":
        return angles < 90
    if split == "random":
        rng = np.random.default_rng(seed)
        mask = np.zeros(len(labels), bool)
        for label in np.unique(labels):
            mask[rng.choice(np.flatnonzero(labels == label), 18, replace=False)] = True
        return mask
    raise ValueError(f"unknown split: {split}")


if __name__ == "__main__":
    download()
