from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from joblib import load

from vision import ROI, compute_mean_gray, load_image_from_bytes, normalize_roi


HEAD_SPOT_TYPES = ["A", "B", "C", "D", "E"]
HEAD_SPOT_CODE = {value: idx for idx, value in enumerate(HEAD_SPOT_TYPES)}
MODEL_PATH = Path(__file__).resolve().parent / "models" / "chick_sex_tree.joblib"


def trait_leanings(wld: float, head_spot: str, mgv: float) -> list[str]:
    leanings: list[str] = []

    leanings.append("Female" if wld >= 3.8 else "Male")

    if head_spot in {"A", "E"}:
        leanings.append("Female")
    elif head_spot == "C":
        leanings.append("Male")

    leanings.append("Female" if mgv < 136.0 else "Male")

    return leanings


def confidence_level(prediction: str, leanings: list[str]) -> str:
    total_votes = len(leanings)
    if total_votes == 0:
        return "Low"

    agree = sum(1 for item in leanings if item == prediction)
    if agree == total_votes and total_votes >= 2:
        return "High"
    if agree >= 1:
        return "Moderate"
    return "Low"


st.set_page_config(page_title="PBR-Check Prototype", layout="centered")

st.title("PBR-Check Prototype")
st.write("Non-invasive chick gender identification (prototype)")

if not MODEL_PATH.exists():
    st.warning("Model file not found. Run model.py first to create the model.")
    st.stop()

model = load(MODEL_PATH)

st.subheader("Inputs")
chick_id = st.text_input("Chick ID", placeholder="CHICK001")
head_spot = st.selectbox("Head Spot Type", HEAD_SPOT_TYPES)
wld = st.number_input("Wing Length Difference (cm)", min_value=0.0, max_value=15.0, value=3.8, step=0.1)

st.markdown("**Upload three photos per chick**")

use_camera = st.checkbox("Use camera capture instead of file upload", value=False)


def load_image_input(label: str, key: str):
    if use_camera:
        return st.camera_input(label, key=key)
    return st.file_uploader(label, type=["png", "jpg", "jpeg"], key=key)


head_image = load_image_input("Head/top image", "head")
wing_image = load_image_input("Wing image", "wing")
leg_image = load_image_input("Leg image (for MGV)", "leg")

mgv_value: float | None = None
roi: ROI | None = None

if head_image is not None:
    head_preview = load_image_from_bytes(head_image.read())
    st.image(head_preview, channels="BGR", caption="Head image")

if wing_image is not None:
    wing_preview = load_image_from_bytes(wing_image.read())
    st.image(wing_preview, channels="BGR", caption="Wing image")

image: np.ndarray | None = None
if leg_image is not None:
    image = load_image_from_bytes(leg_image.read())

if image is not None:
    height, width = image.shape[:2]

    st.image(image, channels="BGR", caption=f"Uploaded image ({width}x{height})")
    st.markdown("**ROI for leg pigmentation**")
    st.info("ROI is a rectangle. X/Y set the top-left corner; Width/Height set the size.")

    use_roi = st.checkbox("Use ROI", value=True)
    if use_roi:
        x = st.slider("ROI X", 0, max(width - 1, 0), 0)
        y = st.slider("ROI Y", 0, max(height - 1, 0), 0)
        w = st.slider("ROI Width", 1, width, min(120, width))
        h = st.slider("ROI Height", 1, height, min(120, height))
        roi = ROI(x, y, w, h)

        preview = image.copy()
        normalized_roi = normalize_roi(preview, roi)
        if normalized_roi is not None:
            cv2.rectangle(
                preview,
                (normalized_roi.x, normalized_roi.y),
                (normalized_roi.x + normalized_roi.w, normalized_roi.y + normalized_roi.h),
                (0, 255, 255),
                2,
            )
        st.image(preview, channels="BGR", caption="ROI preview")

    mgv_value = compute_mean_gray(image, roi)
    st.write(f"Mean Gray Value (MGV): {mgv_value:.3f}")

st.subheader("Result")
if st.button("Run profiling"):
    if mgv_value is None:
        st.error("Please upload a leg image to compute Mean Gray Value.")
        st.stop()

    features = [[wld, HEAD_SPOT_CODE[head_spot], mgv_value]]
    prediction = model.predict(features)[0]

    leanings = trait_leanings(wld, head_spot, mgv_value)
    confidence = confidence_level(prediction, leanings)

    traits_agree = len(set(leanings)) == 1
    if traits_agree:
        profile_text = f"{leanings[0]}-leaning"
    else:
        profile_text = "Uncertain"

    if chick_id.strip():
        st.write(f"Chick ID: {chick_id.strip()}")
    st.write(f"System Result: {profile_text}")
    st.write("Basis of interpretation:")
    st.write(f"- WLD: {wld:.2f} cm")
    st.write(f"- Head spot: {head_spot}")
    st.write(f"- Mean Gray Value (MGV): {mgv_value:.3f}")
    if not traits_agree:
        st.warning("Observed traits do not agree. Please verify with an experienced handler or another validated sexing method.")
    st.caption(f"Confidence Level: {confidence} (prototype)")
