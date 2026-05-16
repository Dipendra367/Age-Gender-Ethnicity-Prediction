# ===================================
# FINAL PRODUCTION-READY APP.PY (November 2025)
# Auto face crop + lighting fix + stop button
# ===================================
import streamlit as st
import torch
import torch.nn as nn
import timm
from torchvision import transforms
from PIL import Image, ImageEnhance
import numpy as np
import cv2
from mtcnn import MTCNN

# ------------------ PAGE SETUP ------------------
st.set_page_config(page_title="Dipendra's Face Analyzer PRO", layout="centered")
st.title("🔥 Dipendra's Face Analyzer 2025 PRO")
st.markdown("**Auto Face Detection + Lighting Fix • Works on real-world & traditional photos • MAE 4.93 years**")


# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    class MultiTaskModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
            feat = self.backbone.num_features
            self.age_head = nn.Sequential(nn.Linear(feat, 1))
            self.gender_head = nn.Sequential(nn.Linear(feat, 2))
            self.race_head = nn.Sequential(nn.Linear(feat, 5))

        def forward(self, x):
            f = self.backbone(x)
            return self.age_head(f).squeeze(-1), self.gender_head(f), self.race_head(f)

    model = MultiTaskModel()
    state_dict = torch.load("best_multitask_model.pth", map_location="cpu")
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model


model = load_model()
detector = MTCNN()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

race_map = ["White", "Black", "Asian", "Indian", "Others"]
gender_map = ["Male", "Female"]


# ------------------ SMART FACE CROP + LIGHTING FIX ------------------
def get_face(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)
    if len(faces) == 0:
        return None

    # Take biggest face
    face = max(faces, key=lambda x: x['box'][2] * x['box'][3])
    x, y, w, h = face['box']

    # Add 30% margin
    margin = int(0.3 * max(w, h))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(rgb.shape[1], x + w + margin)
    y2 = min(rgb.shape[0], y + h + margin)

    cropped = rgb[y1:y2, x1:x2]

    # Lighting enhancement
    pil = Image.fromarray(cropped)
    pil = ImageEnhance.Contrast(pil).enhance(1.4)
    pil = ImageEnhance.Brightness(pil).enhance(1.2)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def predict(image):
    cropped = get_face(image)
    if cropped is None:
        return None, "No face detected — try a clearer photo 😔"

    pil_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
    x = transform(pil_img).unsqueeze(0)

    with torch.no_grad():
        age, gender_logits, race_logits = model(x)
        age = age.item()
        gender = gender_map[gender_logits.argmax(1).item()]
        race = race_map[race_logits.argmax(1).item()]
        conf = torch.softmax(race_logits, dim=1).max().item() * 100

    return cropped, f"**{gender} | {age:.1f} years | {race}**\nConfidence: {conf:.0f}% 🔥"


# ------------------ SESSION STATE ------------------
if "mode" not in st.session_state:
    st.session_state.mode = None
if "running" not in st.session_state:
    st.session_state.running = False

# ------------------ HOME SCREEN ------------------
if st.session_state.mode is None:
    st.markdown("### Choose how you want to test")
    col1, col2 = st.columns(2)
    with col1:
        st.button("📹 Scan Face (Webcam)", use_container_width=True, type="primary",
                  on_click=lambda: [setattr(st.session_state, 'mode', 'webcam'),
                                    setattr(st.session_state, 'running', True)])
    with col2:
        st.button("🖼️ Upload Photo", use_container_width=True, type="primary",
                  on_click=lambda: setattr(st.session_state, 'mode', 'upload'))

# ------------------ WEBCAM MODE ------------------
if st.session_state.mode == "webcam":
    st.markdown("---")
    st.header("📹 Live Face Scan")

    colL, colR = st.columns([3, 1])
    with colL:
        frame_ph = st.empty()
    with colR:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⏹️ STOP WEBCAM", use_container_width=True, type="secondary"):
            st.session_state.running = False
            st.rerun()

    result_ph = st.empty()

    if st.session_state.running:
        cap = cv2.VideoCapture(0)
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.error("Webcam not accessible")
                break

            cropped, text = predict(frame)
            if cropped is not None:
                frame_ph.image(cropped, channels="BGR", caption="Detected Face (enhanced)")
                result_ph.markdown(f"### {text}")
            else:
                frame_ph.image(frame, channels="BGR")
                result_ph.markdown("### Searching for face...")
        cap.release()
    else:
        st.info("Webcam stopped. Click 'Scan Face' to start again.")

# ------------------ UPLOAD MODE ------------------
elif st.session_state.mode == "upload":
    st.markdown("---")
    st.header("🖼️ Upload Photo (Auto crop + lighting fix)")
    uploaded = st.file_uploader("Drop a photo here", type=["jpg", "jpeg", "png", "webp"])

    if uploaded:
        image = Image.open(uploaded)
        frame = np.array(image)
        if frame.shape[2] == 4:  # RGBA
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cropped, text = predict(frame)

        col1, col2 = st.columns(2)
        with col1:
            if cropped is not None:
                st.image(cropped, channels="BGR", use_column_width=True, caption="Detected & Enhanced Face")
            else:
                st.image(frame, channels="BGR", use_column_width=True)
        with col2:
            if cropped is not None:
                st.markdown(f"### Prediction\n{text}")
                st.balloons()
            else:
                st.error(text)

# ------------------ BACK BUTTON ------------------
if st.session_state.mode:
    if st.button("🔙 Back to Home"):
        st.session_state.mode = None
        st.session_state.running = False
        st.rerun()

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown("Made with 🔥 by **Dipendra** • Trained on UTKFace 23k • Now works on real photos!")