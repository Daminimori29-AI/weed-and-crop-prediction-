import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib

from PIL import Image
from pathlib import Path

from weed_info import (
    WEEDS,
    GENERIC_WEED,
    GENERIC_CROP,
    HERBICIDE_SAFETY,
    DISCLAIMER
)


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Crop & Weed Detection",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

CONFIDENCE_THRESHOLD = 0.60

CROPS = [
    "Common wheat",
    "Maize",
    "Sugar beet"
]


# ---------------- CUSTOM THEME ----------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f8f3;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #174d2b;
}

div.stButton > button {
    background-color: #228b50;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    min-height: 45px;
}

div.stButton > button:hover {
    background-color: #14532d;
    color: white;
}

section[data-testid="stFileUploader"] {
    background-color: white;
    padding: 12px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        BASE_DIR / "species_model.keras"
    )


model = load_model()

@st.cache_resource
def load_validation_model():
    return tf.keras.models.load_model(
        BASE_DIR / "validation_model.keras"
    )

validation_model = load_validation_model()


with open(
    BASE_DIR / "species_class_names.json",
    "r"
) as f:

    class_names = json.load(f)


# ---------------- FUNCTIONS ----------------

def show_list(title, items):

    st.subheader(title)

    for item in items:
        st.markdown(f"- {item}")


def show_weed_details(species):

    if species in WEEDS:

        info = WEEDS[species]

        st.subheader(info["common_name"])

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                "**Hindi Name:**",
                info["hindi_name"]
            )

            st.write(
                "**Scientific Name:**",
                info["scientific_name"]
            )

        with col2:

            st.write(
                "**Risk Level:**",
                info["risk"]
            )

        st.write(info["description"])

        st.warning(info["health_hazard"])

        show_list(
            "🛡️ Precautions",
            info["precautions"]
        )

        show_list(
            "🧰 Control Methods",
            info["control"]
        )

    else:

        st.info(
            "General precautions and control methods "
            "for the identified weed."
        )

        show_list(
            "🛡️ Precautions",
            GENERIC_WEED["precautions"]
        )

        show_list(
            "🧰 Control Methods",
            GENERIC_WEED["control"]
        )


def predict_plant(image):

    img = image.resize((64, 64))

    img_array = np.array(
        img,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )[0]

    predicted_index = np.argmax(prediction)

    species = class_names[predicted_index]

    confidence = float(
        prediction[predicted_index]
    )

    return species, confidence, prediction
def check_plant(image):
    img = image.resize((64, 64))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    probability = float(
        validation_model.predict(img_array, verbose=0)[0][0]
    )

    return probability


# ---------------- HEADER ----------------

st.title("🌱 AI Crop & Weed Detection")

st.write(
    "An intelligent plant identification system "
    "powered by Deep Learning and CNN."
)

st.caption(
    "Identify plant species, classify crops and weeds, "
    "and explore useful agricultural information."
)

st.divider()


# ---------------- DETECTION SECTION ----------------

st.header("🔍 Plant Detection")

st.write(
    "Choose how you want to provide the plant image."
)

input_mode = st.radio(
    "Select Image Source",
    [
        "📁 Upload Image",
        "📷 Live Camera"
    ],
    horizontal=True
)


uploaded_image = None


# ---------------- IMAGE UPLOAD ----------------

if input_mode == "📁 Upload Image":

    uploaded_image = st.file_uploader(
        "Choose a plant image",
        type=["jpg", "jpeg", "png"],
        key="plant_uploader"
    )


# ---------------- LIVE CAMERA ----------------

elif input_mode == "📷 Live Camera":

    st.info(
        "Allow camera permission when your browser asks for it."
    )

    uploaded_image = st.camera_input(
        "Capture Plant Image",
        key="plant_camera"
    )


# ---------------- IMAGE PREVIEW ----------------

if uploaded_image is not None:

    image_bytes = uploaded_image.getvalue()

    image_signature = hashlib.sha256(
        image_bytes
    ).hexdigest()

    current_signature = (
        input_mode,
        image_signature
    )

    if st.session_state.get("image_signature") != current_signature:

        st.session_state.pop("result", None)

        st.session_state["image_signature"] = current_signature

    image = Image.open(uploaded_image).convert("RGB")

    st.divider()

    st.subheader("🖼️ Selected Plant Image")

    col1, col2 = st.columns([1, 1])

    with col1:

        st.image(
            image,
            caption="Plant Image",
            use_container_width=True
        )

    with col2:

        st.subheader("Ready for Detection")

        st.write(
            "Your image is ready. Click the button "
            "below to identify the plant."
        )

        if st.button(
            "🌱 Identify Plant",
            use_container_width=True
        ):

            with st.spinner("Analyzing plant image..."):

                plant_probability = check_plant(image)

                if plant_probability < 0.5:
                    st.session_state["result"] = {
                        "is_plant": False
                    }

                else:
                    species, confidence, prediction = predict_plant(image)

                    st.session_state["result"] = {
                        "is_plant": True,
                        "species": species,
                        "confidence": confidence,
                        "predictions": prediction
                    }
# ---------------- DETECTION RESULTS ----------------

result = st.session_state.get("result")

if result is not None:

    st.divider()

    st.header("📊 Detection Results")

    if not result.get("is_plant", True):

        st.error(
            "❌ This is not a plant/crop/weed image. "
            "Please upload another photo."
        )

    else:

        species = result["species"]
        confidence = result["confidence"]
        prediction = result["predictions"]

        if confidence < CONFIDENCE_THRESHOLD:

            st.warning(
                f"Uncertain Prediction: {confidence * 100:.2f}%. "
                "Please upload a clearer plant image."
            )

        else:

            col1, col2 = st.columns(2)

            with col1:

                if species in CROPS:
                    st.success("🌾 CROP DETECTED")
                else:
                    st.error("🌿 WEED DETECTED")

                st.subheader(species)
                st.caption("Predicted Plant Species")

            with col2:

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

            st.divider()

# ---------------- CROP INFORMATION ----------------

        if species in CROPS:

            st.header("🌾 Crop Information")

            st.success(
                f"{species} has been identified as a crop."
            )

            show_list(
                "🛡️ Crop Precautions",
                GENERIC_CROP["precautions"]
            )

 # ---------------- WEED INFORMATION ----------------

        else:

            st.header("🌿 Weed Information")

            show_weed_details(species)

            with st.expander(
                "🧪 Herbicide Safety Instructions"
            ):

                for tip in HERBICIDE_SAFETY:

                    st.markdown(f"- {tip}")

        st.caption(DISCLAIMER)

# ---------------- PREDICTION SCORES ----------------
       

        st.divider()

        with st.expander("📈 View All Prediction Scores"):

            for i, score in enumerate(prediction):

                st.write(
                    f"**{class_names[i]}:** "
                    f"{score * 100:.2f}%"
                )

                st.progress(float(score))


# ---------------- FOOTER ----------------

st.divider()

st.caption("🌱 Smart Plant Identification & Weed Management")

st.caption("Identify plants. Understand weeds. Protect crops.")

# py -3.12 -m streamlit run app.py