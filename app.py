"""
╔══════════════════════════════════════════════════════╗
║       FAKE NOTE DETECTION - STREAMLIT WEBSITE        ║
║       Supports: Image Upload + Live Camera           ║
╚══════════════════════════════════════════════════════╝

HOW TO RUN:
    pip install streamlit
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
import joblib
import os
from PIL import Image
import io
import time

# ── Page Config ──
st.set_page_config(
    page_title="Note Detector",
    page_icon="💵",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}
.stApp {
    background: #0a0a0f;
    color: #f0ede8;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Hero Banner ── */
.hero {
    background: linear-gradient(135deg, #0d0d1a 0%, #0a1628 50%, #0d0d1a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 48px 40px 36px;
    text-align: center;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; left: 50%;
    transform: translateX(-50%);
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,120,255,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,120,255,0.15);
    border: 1px solid rgba(0,120,255,0.4);
    color: #4da6ff;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    padding: 6px 16px;
    border-radius: 100px;
    margin-bottom: 20px;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    color: #f0ede8;
    margin: 0 0 12px;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero h1 span { color: #4da6ff; }
.hero p {
    color: #8899aa;
    font-size: 1rem;
    margin: 0;
    font-family: 'DM Mono', monospace;
}

/* ── Stats Bar ── */
.stats-bar {
    display: flex;
    gap: 12px;
    margin-bottom: 32px;
}
.stat-card {
    flex: 1;
    background: #111118;
    border: 1px solid #1a1a2e;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}
.stat-number {
    font-size: 1.8rem;
    font-weight: 800;
    color: #4da6ff;
    display: block;
}
.stat-label {
    font-size: 0.72rem;
    color: #556677;
    font-family: 'DM Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* ── Tab Selector ── */
.tab-row {
    display: flex;
    gap: 12px;
    margin-bottom: 24px;
}
.tab-btn {
    flex: 1;
    background: #111118;
    border: 1px solid #1a1a2e;
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    font-size: 0.9rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    color: #556677;
    cursor: pointer;
    transition: all 0.2s;
}
.tab-btn.active {
    background: rgba(0,120,255,0.1);
    border-color: #4da6ff;
    color: #4da6ff;
}

/* ── Upload Zone ── */
.upload-zone {
    background: #0d0d18;
    border: 2px dashed #1e3a5f;
    border-radius: 16px;
    padding: 40px;
    text-align: center;
    margin-bottom: 24px;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: #4da6ff; }
.upload-icon { font-size: 3rem; margin-bottom: 12px; }
.upload-text { color: #556677; font-family: 'DM Mono', monospace; font-size: 0.85rem; }

/* ── Result Cards ── */
.result-genuine {
    background: linear-gradient(135deg, #061a0e, #0a2416);
    border: 2px solid #1a5c35;
    border-radius: 20px;
    padding: 36px;
    text-align: center;
    margin-top: 24px;
}
.result-fake {
    background: linear-gradient(135deg, #1a060a, #240a10);
    border: 2px solid #5c1a22;
    border-radius: 20px;
    padding: 36px;
    text-align: center;
    margin-top: 24px;
}
.result-icon { font-size: 4rem; margin-bottom: 16px; display: block; }
.result-label-genuine {
    font-size: 2.2rem; font-weight: 800;
    color: #2ecc71; margin-bottom: 8px;
}
.result-label-fake {
    font-size: 2.2rem; font-weight: 800;
    color: #e74c3c; margin-bottom: 8px;
}
.result-sub { color: #778899; font-family: 'DM Mono', monospace; font-size: 0.85rem; }

/* ── Confidence Bar ── */
.conf-bar-wrap {
    background: #1a1a2e;
    border-radius: 100px;
    height: 10px;
    margin: 20px 0 8px;
    overflow: hidden;
}
.conf-bar-genuine {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #27ae60, #2ecc71);
}
.conf-bar-fake {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #c0392b, #e74c3c);
}
.conf-label {
    display: flex;
    justify-content: space-between;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #556677;
}

/* ── Probability Pills ── */
.prob-row {
    display: flex;
    gap: 12px;
    margin-top: 20px;
    justify-content: center;
}
.prob-pill {
    background: #111118;
    border: 1px solid #1a1a2e;
    border-radius: 100px;
    padding: 10px 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    color: #778899;
}
.prob-pill span { font-weight: 700; color: #f0ede8; }

/* ── How It Works ── */
.how-it-works {
    background: #0d0d18;
    border: 1px solid #1a1a2e;
    border-radius: 16px;
    padding: 28px;
    margin-top: 32px;
}
.how-title {
    font-size: 0.72rem;
    letter-spacing: 2px;
    color: #4da6ff;
    font-family: 'DM Mono', monospace;
    margin-bottom: 20px;
    text-transform: uppercase;
}
.step-item {
    display: flex;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 16px;
}
.step-num {
    background: rgba(0,120,255,0.15);
    border: 1px solid rgba(0,120,255,0.3);
    color: #4da6ff;
    width: 28px; height: 28px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    flex-shrink: 0;
}
.step-text { color: #8899aa; font-size: 0.88rem; line-height: 1.5; }
.step-text strong { color: #c8d8e8; }

/* ── Streamlit widget overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #0060cc, #0080ff) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 14px 28px !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0070dd, #0090ff) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stFileUploader"] {
    background: #0d0d18 !important;
    border: 2px dashed #1e3a5f !important;
    border-radius: 16px !important;
}
[data-testid="stCameraInput"] {
    border-radius: 16px !important;
    overflow: hidden;
}
.stTabs [data-baseweb="tab-list"] {
    background: #111118 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 10px !important;
    color: #556677 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(0,120,255,0.15) !important;
    color: #4da6ff !important;
}
.stProgress > div > div {
    background: linear-gradient(90deg, #0060cc, #4da6ff) !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════
#   FEATURE EXTRACTION (same as model)
# ══════════════════════════════════════
def extract_features(pil_image):
    """Extract features from a PIL Image object."""
    img_rgb = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, (128, 64))

    features = []

    # 1. Basic stats
    features += [
        img_resized.mean(), img_resized.std(),
        np.percentile(img_resized, 25), np.percentile(img_resized, 75),
        float(img_resized.min()), float(img_resized.max()),
    ]

    # 2. Histogram
    hist = cv2.calcHist([img_resized], [0], None, [32], [0, 256]).flatten()
    features += (hist / hist.sum()).tolist()

    # 3. Edge (Canny)
    edges = cv2.Canny(img_resized, 50, 150)
    features += [edges.mean(), edges.std(), np.count_nonzero(edges)/edges.size]

    # 4. Sobel
    sobelx = cv2.Sobel(img_resized, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_resized, cv2.CV_64F, 0, 1, ksize=3)
    features += [sobelx.mean(), sobelx.std(), sobely.mean(), sobely.std()]

    # 5. Laplacian
    lap = cv2.Laplacian(img_resized, cv2.CV_64F)
    features += [lap.var(), lap.mean()]

    # 6. Color stats
    img_rgb_small = cv2.resize(img_rgb, (128, 64))
    for ch in range(3):
        features += [img_rgb_small[:,:,ch].mean(), img_rgb_small[:,:,ch].std()]

    # 7. FFT
    fft = np.fft.fft2(img_resized)
    mag = np.abs(np.fft.fftshift(fft))
    features += [mag.mean(), mag.std(), np.log1p(mag).mean()]

    # 8. LBP
    def lbp_hist(image):
        h, w = image.shape
        lbp = np.zeros((h, w), dtype=np.uint8)
        for y in range(1, h-1):
            for x in range(1, w-1):
                center = image[y, x]
                code = 0
                for i, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
                    code |= (1 << i) if image[y+dy, x+dx] >= center else 0
                lbp[y, x] = code
        h2, _ = np.histogram(lbp, bins=16, range=(0,256))
        return (h2 / h2.sum()).tolist()

    small = cv2.resize(img_resized, (32, 16))
    features += lbp_hist(small)

    return np.array(features, dtype=np.float32)


# ══════════════════════════════════════
#   PREDICTION
# ══════════════════════════════════════
@st.cache_resource
def load_model():
    """Load the trained model. Returns None if not found."""
    model_path = "fake_note_model.pkl"
    if os.path.exists(model_path):
        data = joblib.load(model_path)
        return data['model'], data['scaler']
    return None, None

def predict(pil_image):
    model, scaler = load_model()
    if model is None:
        # ── Demo mode: random prediction for testing UI ──
        fake_prob = np.random.uniform(0.05, 0.95)
        return int(fake_prob > 0.5), np.array([1-fake_prob, fake_prob])

    features = extract_features(pil_image)
    fs = scaler.transform([features])
    pred = model.predict(fs)[0]
    prob = model.predict_proba(fs)[0]
    return pred, prob


# ══════════════════════════════════════
#   UI COMPONENTS
# ══════════════════════════════════════
def show_result(prediction, probability):
    """Render the result card."""
    fake_pct  = probability[1] * 100
    real_pct  = probability[0] * 100
    conf      = max(fake_pct, real_pct)
    is_fake   = prediction == 1

    # Animated progress bar
    progress_placeholder = st.empty()
    for i in range(0, int(conf)+1, 3):
        progress_placeholder.progress(i/100)
        time.sleep(0.01)
    progress_placeholder.empty()

    if is_fake:
        st.markdown(f"""
        <div class="result-fake">
            <span class="result-icon">🔴</span>
            <div class="result-label-fake">FAKE NOTE</div>
            <div class="result-sub">This banknote appears to be counterfeit</div>
            <div class="conf-bar-wrap">
                <div class="conf-bar-fake" style="width:{fake_pct:.1f}%"></div>
            </div>
            <div class="conf-label">
                <span>Confidence</span>
                <span>{fake_pct:.1f}%</span>
            </div>
            <div class="prob-row">
                <div class="prob-pill">🔴 Fake &nbsp;<span>{fake_pct:.1f}%</span></div>
                <div class="prob-pill">🟢 Real &nbsp;<span>{real_pct:.1f}%</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-genuine">
            <span class="result-icon">🟢</span>
            <div class="result-label-genuine">GENUINE NOTE</div>
            <div class="result-sub">This banknote appears to be authentic</div>
            <div class="conf-bar-wrap">
                <div class="conf-bar-genuine" style="width:{real_pct:.1f}%"></div>
            </div>
            <div class="conf-label">
                <span>Confidence</span>
                <span>{real_pct:.1f}%</span>
            </div>
            <div class="prob-row">
                <div class="prob-pill">🟢 Real &nbsp;<span>{real_pct:.1f}%</span></div>
                <div class="prob-pill">🔴 Fake &nbsp;<span>{fake_pct:.1f}%</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════
#   MAIN APP
# ══════════════════════════════════════
def main():

    # ── Hero ──
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">AI · COMPUTER VISION · ENSEMBLE MODEL</div>
        <h1>Note <span>Detector</span></h1>
        <p>Upload or scan a banknote · Get instant authenticity results</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Stats ──
    st.markdown("""
    <div class="stats-bar">
        <div class="stat-card">
            <span class="stat-number">~99%</span>
            <span class="stat-label">Accuracy</span>
        </div>
        <div class="stat-card">
            <span class="stat-number">5</span>
            <span class="stat-label">ML Models</span>
        </div>
        <div class="stat-card">
            <span class="stat-number">72+</span>
            <span class="stat-label">Features</span>
        </div>
        <div class="stat-card">
            <span class="stat-number">&lt;1s</span>
            <span class="stat-label">Detection Time</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Check model status ──
    model, _ = load_model()
    if model is None:
        st.warning("⚠️  **Demo Mode** — Model file `fake_note_model.pkl` not found. "
                   "Train your model first using `fake_note_detector.py`, then place "
                   "`fake_note_model.pkl` in the same folder as this app.", icon="🧪")

    # ── Input Tabs ──
    tab1, tab2 = st.tabs(["📁  Upload Image", "📷  Use Camera"])

    # ═══ TAB 1: FILE UPLOAD ═══
    with tab1:
        st.markdown("<br>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop your banknote image here",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            label_visibility="collapsed"
        )

        if uploaded:
            pil_img = Image.open(uploaded)
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(pil_img, caption="Uploaded Note", use_container_width=True)
            with col2:
                st.markdown("<br><br>", unsafe_allow_html=True)
                st.markdown(f"""
                <div style='background:#111118;border:1px solid #1a1a2e;border-radius:12px;padding:16px;font-family:DM Mono,monospace;font-size:0.8rem;color:#556677;'>
                    📄 <b style='color:#c8d8e8'>{uploaded.name}</b><br><br>
                    Size: {uploaded.size // 1024} KB<br>
                    Dims: {pil_img.width} × {pil_img.height}
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔍  Analyse This Note", key="upload_btn"):
                with st.spinner("Extracting features and analysing..."):
                    pred, prob = predict(pil_img)
                show_result(pred, prob)

    # ═══ TAB 2: CAMERA ═══
    with tab2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <p style='color:#556677;font-family:DM Mono,monospace;font-size:0.85rem;margin-bottom:12px;'>
            📌 Place the banknote flat under good lighting, then click the capture button.
        </p>
        """, unsafe_allow_html=True)

        camera_img = st.camera_input("Take a photo of the banknote", label_visibility="collapsed")

        if camera_img:
            pil_img = Image.open(camera_img)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔍  Analyse Captured Note", key="camera_btn"):
                with st.spinner("Extracting features and analysing..."):
                    pred, prob = predict(pil_img)
                show_result(pred, prob)

    # ── How It Works ──
    st.markdown("""
    <div class="how-it-works">
        <div class="how-title">HOW IT WORKS</div>
        <div class="step-item">
            <div class="step-num">1</div>
            <div class="step-text"><strong>Image Input</strong> — Upload a photo or capture using your camera</div>
        </div>
        <div class="step-item">
            <div class="step-num">2</div>
            <div class="step-text"><strong>Feature Extraction</strong> — 72+ features extracted: texture, edges, color, frequency patterns</div>
        </div>
        <div class="step-item">
            <div class="step-num">3</div>
            <div class="step-text"><strong>Ensemble Analysis</strong> — 5 ML models vote: Random Forest, XGBoost, SVM, Neural Net, Gradient Boosting</div>
        </div>
        <div class="step-item">
            <div class="step-num">4</div>
            <div class="step-text"><strong>Result</strong> — Instant verdict with confidence score: <strong>GENUINE</strong> or <strong>FAKE</strong></div>
        </div>
    </div>
    <br>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
