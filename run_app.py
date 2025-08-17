import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("UAV Project Results")

st.header("Stitched Image")
stitched_path = "stitchedOutput1.png"
stitched_img = cv2.imread(stitched_path)
if stitched_img is not None:
    st.image(Image.fromarray(cv2.cvtColor(stitched_img, cv2.COLOR_BGR2RGB)), caption="Stitched Image")
else:
    st.warning("Stitched image not found.")

st.header("Detected Areas")
areas_path = "area_detection/detected_areas.jpg"
areas_img = cv2.imread(areas_path)
if areas_img is not None:
    st.image(Image.fromarray(cv2.cvtColor(areas_img, cv2.COLOR_BGR2RGB)), caption="Detected Areas")
else:
    st.warning("Detected areas image not found.")

st.header("Detected Diseases")
disease_path = "area_detection/detected_diseases.jpg"
disease_img = cv2.imread(disease_path)
if disease_img is not None:
    st.image(Image.fromarray(cv2.cvtColor(disease_img, cv2.COLOR_BGR2RGB)), caption="Detected Diseases")
else:
    st.warning("Detected diseases image not found.")

st.header("Tree Count")
tree_count_path = "count_trees/detected_trees.jpg"
tree_img = cv2.imread(tree_count_path)
if tree_img is not None:
    st.image(Image.fromarray(cv2.cvtColor(tree_img, cv2.COLOR_BGR2RGB)), caption="Detected Trees")
else:
    st.warning("Detected trees image not found.")


