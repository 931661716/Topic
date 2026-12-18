"""Demo. Run with: python -m streamlit run app.py"""
import time

import numpy as np
import streamlit as st

from dataset import decode, load, query_mask
from features import FEATURES, extract
from retrieval import DISTANCES, get_features, search

st.set_page_config(page_title="Image retrieval", layout="wide")


@st.cache_resource(show_spinner="Loading COIL-100...")
def load_data():
    return load()


@st.cache_resource(show_spinner="Loading features...")
def load_features(name):
    return get_features(load_data()[0], name)


images, labels, angles = load_data()
mask = query_mask(labels, angles, "angle")
database = np.flatnonzero(~mask)

st.title("Image retrieval with global features")
with st.sidebar:
    feature = st.selectbox("Feature", list(FEATURES), index=list(FEATURES).index("color"))
    distance = st.selectbox("Distance", list(DISTANCES), index=list(DISTANCES).index("chi2"))
    k = st.slider("K", 1, 20, 10)
    source = st.radio("Query", ["From the dataset", "Upload an image"])
    label = None
    if source == "From the dataset":
        label = st.number_input("Object", 1, 100, 1)
        angle = st.slider("Angle", 0, 85, 0, step=5)
        query = images[np.flatnonzero((labels == label) & (angles == angle))[0]]
    else:
        file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp"])
        if file is None:
            st.info("Upload an image to search.")
            st.stop()
        query = decode(file.getvalue())
        if query is None:
            st.error("This file could not be read as an image.")
            st.stop()

db = load_features(feature)[database]
start = time.perf_counter()
found, dists = search(extract(query, feature), db, k, distance)
elapsed = (time.perf_counter() - start) * 1000

st.image(query, channels="BGR", width=180, caption="Query")
summary = f"Searched {len(database)} images in {elapsed:.1f} ms"
if label is not None:
    summary += f" | Precision@{k}: {(labels[database[found]] == label).mean():.2f}"
st.write(summary)

columns = st.columns(5)
for n, (i, d) in enumerate(zip(database[found], dists)):
    mark = "" if label is None else ("✅ " if labels[i] == label else "❌ ")
    columns[n % 5].image(images[i], channels="BGR", width=150,
                         caption=f"{mark}#{n + 1} object {labels[i]}, {angles[i]}°, d={d:.3f}")
