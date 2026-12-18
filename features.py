"""Global features: each function turns one BGR image into one vector."""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

SIZE = 128
_hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def color(img):
    """HSV histogram (16 x 4 x 4 = 256 values): which colors are present."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4],
                        [0, 180, 0, 256, 0, 256]).ravel()
    return hist / hist.sum()


def hog(img):
    """HOG (1764 values): edge directions per cell, which describes shape."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    return _hog.compute(small).ravel()


def lbp(img):
    """Uniform LBP histograms at two scales (10 + 26 values): texture."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    parts = []
    for points, radius in ((8, 1), (24, 3)):
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist = np.bincount(codes.astype(int).ravel(), minlength=points + 2)
        parts.append(hist / hist.sum())
    return np.concatenate(parts) / 2


def combined(img):
    """All three, each scaled to unit length so that they weigh the same."""
    parts = [f(img) for f in (color, hog, lbp)]
    return np.concatenate([p / (np.linalg.norm(p) + 1e-10) for p in parts])


FEATURES = {"color": color, "hog": hog, "lbp": lbp, "combined": combined}


def extract(img, name):
    if img.shape[:2] != (SIZE, SIZE):
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return FEATURES[name](img).astype(np.float32)
