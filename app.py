from pathlib import Path
import PIL
import os
import streamlit as st
import settings
import helper

# Fix for pafy
os.environ["PAFY_BACKEND"] = "internal"

# Page Configuration
st.set_page_config(
    page_title="Waste Detection and Classification Using Deep Learning",
    page_icon="🎃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# WASTE TYPE MAPPING LOGIC
# =========================
def map_waste_type(detected_class):
    biodegradable = ['paper', 'cardboard', 'organic', 'food', 'banana', 'vegetable']
    non_biodegradable = ['plastic', 'metal', 'glass', 'can', 'bottle']

    detected_class = detected_class.lower()

    if detected_class in biodegradable:
        return "Biodegradable"
    elif detected_class in non_biodegradable:
        return "Non-Biodegradable"
    else:
        return "Unknown"

# =========================
# MAIN TITLE
# =========================
st.title("Waste Detection and Classification Using Deep Learning")

# =========================
# SIDEBAR - MODEL SETTINGS
# =========================
st.sidebar.header("ML Model Config")

model_type = st.sidebar.radio("Select Task", ['Detection'])

confidence = float(st.sidebar.slider(
    "Select Model Confidence", 25, 100, 40)) / 100

# Select Model Path
if model_type == 'Detection':
    model_path = Path(settings.DETECTION_MODEL)
elif model_type == 'Segmentation':
    model_path = Path(settings.SEGMENTATION_MODEL)

# =========================
# LOAD YOLO MODEL
# =========================
try:
    model = helper.load_model(model_path)
except Exception as ex:
    st.error(f"Unable to load model. Check the specified path: {model_path}")
    st.error(ex)

# =========================
# SOURCE SELECTION
# =========================
st.sidebar.header("Image/Video Config")
source_radio = st.sidebar.radio("Select Source", settings.SOURCES_LIST)

source_img = None

# =========================
# IMAGE DETECTION SECTION
# =========================
if source_radio == settings.IMAGE:

    source_img = st.sidebar.file_uploader(
        "Choose an image...", type=("jpg", "jpeg", "png", 'bmp', 'webp'))

    col1, col2 = st.columns(2)

    # -------- LEFT SIDE (INPUT IMAGE) --------
    with col1:
        try:
            if source_img is None:
                default_image_path = str(settings.DEFAULT_IMAGE)
                st.image(default_image_path, caption="Default Image",
                         use_container_width=True)
            else:
                uploaded_image = PIL.Image.open(source_img)
                st.image(source_img, caption="Uploaded Image",
                         use_container_width=True)
        except Exception as ex:
            st.error("Error occurred while opening the image.")
            st.error(ex)

    # -------- RIGHT SIDE (DETECTION OUTPUT) --------
    with col2:
        if source_img is None:
            default_detected_image_path = str(settings.DEFAULT_DETECT_IMAGE)
            st.image(default_detected_image_path, caption="Detected Image",
                     use_container_width=True)

        else:
            if st.sidebar.button('Detect Objects'):

                # MODEL PREDICTION
                res = model.predict(uploaded_image, conf=confidence)

                boxes = res[0].boxes
                names = model.names

                res_plotted = res[0].plot()[:, :, ::-1]

                st.image(res_plotted, caption='Detected Image',
                         use_container_width=True)

                # =========================
                # DETECTION DETAILS WITH BIO/NON-BIO
                # =========================
                with st.expander("Detection Results & Waste Type"):
                    if len(boxes) == 0:
                        st.warning("No objects detected.")
                    else:
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            class_name = names[cls_id]

                            waste_type = map_waste_type(class_name)

                            st.write(f"Detected Object: **{class_name}**")
                            st.write(f"Waste Type: **{waste_type}**")
                            st.write(f"Confidence: **{float(box.conf[0]):.2f}**")
                            st.markdown("---")

# =========================
# WEBCAM DETECTION SECTION
# =========================
elif source_radio == settings.WEBCAM:
    helper.play_webcam(confidence, model)

else:
    st.error("Please select a valid source type!")
