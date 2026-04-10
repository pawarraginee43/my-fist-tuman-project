import streamlit as st
import numpy as np
from model import load_model, class_names
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="wide",
)

PAGE_STYLE = """
<style>
body {
    color: #111827;
    background: #eef2ff;
}
.main > div.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
}
.hero {
    text-align: center;
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.3rem;
}
.hero-subtitle {
    color: #475569;
    font-size: 1.05rem;
    margin-bottom: 1rem;
}
.card,
.summary-card,
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 20px 45px rgba(15, 23, 42, 0.06);
}
.section-title {
    display: inline-block;
    border-left: 4px solid #6366f1;
    padding-left: 12px;
    margin-bottom: 1rem;
    color: #0f172a;
    font-size: 1.2rem;
    font-weight: 700;
}
.image-box {
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid #cbd5e1;
    margin-bottom: 1rem;
}
.metric {
    background: #eef2ff;
    border-radius: 16px;
    padding: 18px;
    text-align: center;
}
.metric-title {
    color: #475569;
    font-size: 0.95rem;
    margin-bottom: 0.5rem;
}
.metric-value {
    color: #111827;
    font-size: 1.8rem;
    font-weight: 700;
}
.button-container {
    text-align: center;
    margin-top: 1rem;
}
.footer {
    color: #64748b;
    font-size: 0.95rem;
    text-align: center;
    padding-top: 1.5rem;
}
</style>
"""

MEDICAL_INFO = {
    "Glioma": {
        "Origin": "Tumors that arise from the brain's glial cells, which support nerve cells.",
        "Symptoms": "Headaches, seizures, nausea, vision changes, speech difficulties, or balance issues.",
        "Diagnosis": "MRI or CT scans followed by biopsy to determine tumor type and grade.",
        "Treatment": "Surgery is usually first-line, often followed by radiation and chemotherapy.",
        "Outlook": "Prognosis depends on grade and subtype; lower grades have a better long-term outlook.",
    },
    "Meningioma": {
        "Origin": "Tumors that grow from the meninges, the protective layers around the brain and spinal cord.",
        "Symptoms": "Headaches, vision or hearing changes, seizures, weakness, or personality shifts.",
        "Diagnosis": "MRI or CT scan with contrast and sometimes a biopsy for confirmation.",
        "Treatment": "Small tumors may be monitored; larger growths usually need surgery or radiation.",
        "Outlook": "Many are slow-growing and benign, with a generally favorable outcome after treatment.",
    },
    "Pituitary Tumor": {
        "Origin": "Tumors that form in the pituitary gland, which controls key hormones.",
        "Symptoms": "Hormone imbalances, vision problems, fatigue, weight changes, and headaches.",
        "Diagnosis": "MRI of the brain and hormone blood tests are used to confirm the diagnosis.",
        "Treatment": "Surgery is common, sometimes combined with radiation or hormone therapy.",
        "Outlook": "Most patients respond well with proper follow-up and hormone management.",
    },
    "No Tumor": {
        "Origin": "No detectable brain tumor was identified in the uploaded image.",
        "Symptoms": "This result does not rule out medical issues. Seek a specialist if symptoms continue.",
        "Diagnosis": "A medical professional should review clinical findings and imaging results.",
        "Treatment": "No tumor-specific treatment is needed based on this prediction alone.",
        "Outlook": "Follow-up with a physician is still recommended for any concerning symptoms.",
    },
}


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((224, 224))
    arr = np.array(image) / 255.0
    if arr.ndim == 2:
        arr = np.stack((arr,) * 3, axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[..., :3]
    return np.expand_dims(arr, axis=0)


def get_medical_info(tumor_type: str) -> dict:
    return MEDICAL_INFO.get(tumor_type, {})


def render_medical_section(info: dict) -> None:
    for heading, text in info.items():
        st.markdown(f"#### {heading}")
        st.markdown(f"{text}")
        st.write("---")


def main() -> None:
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><div class="hero-title">🧠 Brain Tumor Classification Dashboard</div>'
        '<div class="hero-subtitle">Upload your MRI scan and review a clean, professional prediction summary.</div></div>',
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except Exception as error:
        model = None
        st.error(f"Failed to load the model: {error}")

    with st.container():
        left_col, right_col = st.columns([2, 1])

        with left_col:
            st.markdown('<div class="section-title">Image Input</div>', unsafe_allow_html=True)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            uploaded_file = st.file_uploader("Upload an MRI image", type=["jpg", "jpeg", "png"])
            if uploaded_file:
                try:
                    image = Image.open(uploaded_file)
                except UnidentifiedImageError:
                    st.error("Please upload a valid JPG or PNG image.")
                    st.markdown('</div>', unsafe_allow_html=True)
                    return
                except Exception as error:
                    st.error(f"Unable to open the image: {error}")
                    st.markdown('</div>', unsafe_allow_html=True)
                    return

                st.markdown('<div class="image-box">', unsafe_allow_html=True)
                st.image(image, caption="Uploaded MRI Image", use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="button-container">', unsafe_allow_html=True)
                classify = st.button("Classify 🚀")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("Upload an MRI image to start the classification process.")

            st.markdown('</div>', unsafe_allow_html=True)

        with right_col:
            st.markdown('<div class="section-title">Model Overview</div>', unsafe_allow_html=True)
            st.markdown('<div class="summary-card">', unsafe_allow_html=True)
            st.write("**Model:** Brain tumor classifier")
            st.write("**Input size:** 224 × 224 × 3")
            st.write("**Classes:** Glioma, Meningioma, Pituitary Tumor, No Tumor")
            st.write("**Purpose:** Educational prediction and summary view")
            st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file:
        if classify:
            if model is None:
                st.error("The model is not available. Please verify the saved model.")
            else:
                with st.spinner("Running prediction..."):
                    try:
                        img_array = preprocess_image(image)
                        predictions = model.predict(img_array)
                        predictions = np.array(predictions)
                        if predictions.ndim > 1:
                            predictions = predictions.flatten()
                        predicted_index = int(np.argmax(predictions))
                        tumor_type = class_names[predicted_index]
                        confidence_value = float(np.max(predictions))
                    except Exception as error:
                        st.error(f"Prediction failed: {error}")
                        st.markdown(
                            "<div class='footer'>This app is for educational purposes only and not for medical diagnosis.</div>",
                            unsafe_allow_html=True,
                        )
                        return

                result_col1, result_col2 = st.columns([2, 1])
                with result_col1:
                    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.success(f"Predicted Tumor Type: {tumor_type}")
                    st.markdown(f"**Confidence:** {confidence_value * 100:.1f}%")
                    st.progress(min(max(confidence_value, 0.0), 1.0))
                    st.markdown('</div>', unsafe_allow_html=True)

                with result_col2:
                    st.markdown('<div class="section-title">Quick Metrics</div>', unsafe_allow_html=True)
                    metrics = st.container()
                    metric_cols = metrics.columns(2)
                    metric_cols[0].markdown(
                        '<div class="metric"><div class="metric-title">Top class</div><div class="metric-value">{}</div></div>'.format(tumor_type),
                        unsafe_allow_html=True,
                    )
                    metric_cols[1].markdown(
                        '<div class="metric"><div class="metric-title">Confidence</div><div class="metric-value">{:.1f}%</div></div>'.format(confidence_value * 100),
                        unsafe_allow_html=True,
                    )

                st.markdown('<div class="section-title">Medical Summary</div>', unsafe_allow_html=True)
                medical_info = get_medical_info(tumor_type)
                if medical_info:
                    render_medical_section(medical_info)
                else:
                    st.write("Medical information is not available for this tumor type.")

    st.markdown(
        "<div class='footer'>This app is for educational purposes only and not for medical diagnosis.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
