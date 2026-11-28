import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile

# Configuration de la page
st.set_page_config(
    page_title="Détection Port du Casque - YOLOv8",
    page_icon="🪖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS pour le dashboard
st.markdown("""
    <style>
        .main {
            background-color: #0E1117;
        }
        .metric-card {
            background-color: #1E2130;
            border-radius: 10px;
            padding: 15px;
            border: 1px solid #31333F;
            text-align: center;
        }
        .stat-value {
            font-size: 28px;
            font-weight: bold;
        }
        .conforme { color: #00E676; }
        .infraction { color: #FF5252; }
    </style>
""", unsafe_allow_html=True)

# Chargement du modèle avec cache
@st.cache_resource
def load_model():
    return YOLO('best.pt')

try:
    model = load_model()
except Exception as e:
    st.error(f"Erreur lors du chargement de 'best.pt' : {e}")
    st.stop()

# Identification automatique des index de classes
def get_class_indices(names_dict):
    without_idx = []
    with_idx = []
    for idx, name in names_dict.items():
        clean_name = str(name).lower().replace(" ", "").replace("-", "").replace("_", "")
        if "without" in clean_name or "no" in clean_name or "head" in clean_name:
            without_idx.append(idx)
        else:
            with_idx.append(idx)
    return with_idx, without_idx

WITH_HELMET_IDS, WITHOUT_HELMET_IDS = get_class_indices(model.names)

def draw_custom_boxes(image_rgb, boxes):
    """
    Trace les boîtes englobantes avec des couleurs strictes :
    - Vert pour 'With Helmet'
    - Rouge pour 'Without Helmet'
    """
    img = image_rgb.copy()
    with_helmet_count = 0
    without_helmet_count = 0

    COLOR_WITH_HELMET = (0, 230, 118)    # Vert vif
    COLOR_WITHOUT_HELMET = (255, 23, 68)  # Rouge vif

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        raw_name = str(model.names.get(cls_id, cls_id))
        clean_name = raw_name.lower().replace(" ", "").replace("-", "").replace("_", "")

        is_without_helmet = (
            cls_id in WITHOUT_HELMET_IDS or 
            "without" in clean_name or 
            "no" in clean_name
        )

        if is_without_helmet:
            color = COLOR_WITHOUT_HELMET
            label = f"Without Helmet {conf:.2f}"
            without_helmet_count += 1
        else:
            color = COLOR_WITH_HELMET
            label = f"With Helmet {conf:.2f}"
            with_helmet_count += 1

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, max(th + 10, y1)), color, -1)
        
        cv2.putText(
            img, 
            label, 
            (x1 + 3, max(th, y1 - 5)), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2, 
            cv2.LINE_AA
        )

    return img, with_helmet_count, without_helmet_count

# Barre latérale
st.sidebar.title("⚙️ Paramètres")
conf_threshold = st.sidebar.slider("Seuil de confiance (Confidence)", min_value=0.10, max_value=1.0, value=0.25, step=0.05)
mode = st.sidebar.radio("Source d'entrée :", ["🖼️ Image", "🎥 Vidéo", "📷 Webcam en direct"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Projet :** Bike Helmet Detection")
st.sidebar.markdown("**Modèle :** YOLOv8 Nano fine-tuné")
st.sidebar.markdown("**Classes détectées par le modèle :**")
for idx, name in model.names.items():
    st.sidebar.markdown(f"- ID `{idx}` : **{name}**")

# En-tête principal
st.title("🪖 Surveillance Automatisée du Port du Casque")
st.markdown("Système d'aide à la sécurité routière par détection d'objets en temps réel.")

# ----------------- MODE IMAGE -----------------
if mode == "🖼️ Image":
    uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        with st.spinner("Analyse en cours..."):
            results = model.predict(img_array, conf=conf_threshold)
            annotated_frame, with_h, without_h = draw_custom_boxes(img_array, results[0].boxes)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div>Casques Portés (Conformes)</div>
                    <div class="stat-value conforme">✅ {with_h}</div>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div>Sans Casque (Infractions)</div>
                    <div class="stat-value infraction">🚨 {without_h}</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Image Originale")
            st.image(image, use_container_width=True)
        with c_right:
            st.subheader("Détections YOLOv8 (Code Couleur)")
            st.image(annotated_frame, use_container_width=True)

# ----------------- MODE VIDÉO -----------------
elif mode == "🎥 Vidéo":
    uploaded_video = st.file_uploader("Choisissez une vidéo...", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        
        cap = cv2.VideoCapture(tfile.name)
        st_frame = st.empty()
        stats_placeholder = st.empty()
        stop_btn = st.button("Arrêter la lecture")

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = model.predict(frame_rgb, conf=conf_threshold, verbose=False)
            annotated_frame, with_h, without_h = draw_custom_boxes(frame_rgb, results[0].boxes)
            
            st_frame.image(annotated_frame, use_container_width=True)
            stats_placeholder.markdown(f"**Conformes (Casque) :** :green[{with_h}] | **Infractions (Sans Casque) :** :red[{without_h}]")
            
        cap.release()

# ----------------- MODE WEBCAM (LIVE + CAPTURE PHOTO) -----------------
elif mode == "📷 Webcam en direct":
    tab_live, tab_pic = st.tabs(["🎥 Suivi en temps réel (Live)", "📸 Prendre une photo (Capture)"])

    # --- ONGLET 1 : LIVE TRACKING ---
    with tab_live:
        st.subheader("Flux Vidéo en Temps Réel")
        run_webcam = st.checkbox("🟢 Activer la caméra en direct", value=False)
        
        col1, col2 = st.columns(2)
        metric_with = col1.empty()
        metric_without = col2.empty()
        frame_placeholder = st.empty()

        if run_webcam:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Impossible d'accéder à la webcam. Vérifiez qu'elle n'est pas utilisée par un autre onglet.")
            else:
                while run_webcam:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Erreur de lecture du flux vidéo.")
                        break
                    
                    frame = cv2.flip(frame, 1)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    results = model.predict(frame_rgb, conf=conf_threshold, verbose=False)
                    annotated_frame, with_h, without_h = draw_custom_boxes(frame_rgb, results[0].boxes)
                    
                    frame_placeholder.image(annotated_frame, use_container_width=True)
                    
                    metric_with.markdown(f"""
                        <div class="metric-card">
                            <div>Casques Portés (Conformes)</div>
                            <div class="stat-value conforme">✅ {with_h}</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    metric_without.markdown(f"""
                        <div class="metric-card">
                            <div>Sans Casque (Infractions)</div>
                            <div class="stat-value infraction">🚨 {without_h}</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                cap.release()
        else:
            st.info("Cochez la case **🟢 Activer la caméra en direct** pour démarrer le suivi en temps réel.")

    # --- ONGLET 2 : PRENDRE UNE PHOTO ---
    with tab_pic:
        st.subheader("Capture Photo Instantanée")
        st.caption("Assurez-vous que la caméra en direct (onglet 1) est désactivée avant d'utiliser la capture photo.")
        img_file = st.camera_input("Prenez une photo avec la webcam")
        
        if img_file is not None:
            image = Image.open(img_file).convert("RGB")
            img_array = np.array(image)
            
            results = model.predict(img_array, conf=conf_threshold)
            annotated_frame, with_h, without_h = draw_custom_boxes(img_array, results[0].boxes)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                    <div class="metric-card">
                        <div>Casques Portés (Conformes)</div>
                        <div class="stat-value conforme">✅ {with_h}</div>
                    </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                    <div class="metric-card">
                        <div>Sans Casque (Infractions)</div>
                        <div class="stat-value infraction">🚨 {without_h}</div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("---")
            st.image(annotated_frame, use_container_width=True)