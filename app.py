"""Streamlit interface for Face Match App."""
from io import BytesIO
from pathlib import Path
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from face_engine import FaceEngine, FaceEngineError, FaceResult

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models" / "buffalo_l"
DEFAULT_THRESHOLD = 0.50
TYPES = ["jpg","jpeg","png","webp","bmp","tif","tiff"]
st.set_page_config(page_title="Face Match App", page_icon="👤", layout="wide")
st.markdown("<style>.block-container{max-width:1100px;padding-top:2rem}div.stButton>button{font-weight:700;min-height:3rem}</style>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading CPU face recognition models…")
def get_engine(): return FaceEngine(MODEL_DIR)

def uploaded_preview(uploaded):
    try:
        with Image.open(BytesIO(uploaded.getvalue())) as source: image = ImageOps.exif_transpose(source).convert("RGB")
        st.image(image, width="stretch")
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError): st.error("Unable to decode this image.")

def face_preview(label: str, result: FaceResult):
    if result.face_count > 1: st.warning(f"Multiple faces detected in {label}. The largest face was selected.")
    st.image(result.detection_preview_rgb, caption=f"{label} — selected face", width="stretch")
    a,b = st.columns([2,1]); x1,y1,x2,y2 = result.bounding_box
    with a:
        st.caption(f"Faces: {result.face_count} · Box: ({x1}, {y1})–({x2}, {y2}) · Inference: {result.inference_size[0]}×{result.inference_size[1]}")
        if result.was_resized: st.caption("Large source image resized for inference.")
    with b: st.image(result.face_crop_rgb, caption="Selected face", width="stretch")

st.title("Face Match App")
st.write("Compare two facial photographs to estimate whether they belong to the same person.")
st.caption("Images are processed in memory using local models on CPU and are not saved.")
left,right = st.columns(2, gap="large")
with left:
    st.subheader("Image 1"); image1 = st.file_uploader("Upload or browse", type=TYPES, key="one")
    if image1: uploaded_preview(image1)
with right:
    st.subheader("Image 2"); image2 = st.file_uploader("Upload or browse", type=TYPES, key="two")
    if image2: uploaded_preview(image2)
st.divider()
threshold = st.slider("Match Threshold", 0.20, 0.80, DEFAULT_THRESHOLD, 0.01, help="Higher is stricter. This score is not a probability.")
_,center,_ = st.columns([1,1.4,1])
with center: clicked = st.button("Compare Faces", type="primary", width="stretch")
if clicked:
    if image1 is None or image2 is None: st.warning("Please upload both images before comparing faces.")
    else:
        try: engine = get_engine()
        except FaceEngineError as exc: st.error(str(exc)); st.stop()
        results = {}
        for label,uploaded in (("Image 1",image1),("Image 2",image2)):
            try:
                with st.spinner(f"Processing {label} on CPU…"): results[label] = engine.extract_face(uploaded.getvalue())
            except FaceEngineError as exc:
                message = str(exc); st.error(f"No face could be detected in {label}." if message == "No face could be detected." else f"{label}: {message}")
        if len(results) == 2:
            score = engine.cosine_similarity(results["Image 1"].embedding, results["Image 2"].embedding); match = score >= threshold
            st.divider(); st.header("Results")
            (st.success if match else st.error)("MATCH — Likely Same Person" if match else "NO MATCH — Likely Different Person", icon="✅" if match else "❌")
            a,b,c = st.columns(3); a.metric("Decision", "MATCH" if match else "NO MATCH"); b.metric("Cosine Similarity", f"{score:.4f}"); c.metric("Current Threshold", f"{threshold:.2f}")
            st.caption("Cosine similarity is a model score, not a calibrated probability or guaranteed confidence.")
            p1,p2 = st.columns(2, gap="large")
            with p1: face_preview("Image 1", results["Image 1"])
            with p2: face_preview("Image 2", results["Image 2"])
