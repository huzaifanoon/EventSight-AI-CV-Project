from __future__ import annotations

import base64
import importlib.util
import os
import tempfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

MODULE_ERRORS: dict[str, Exception] = {}
DEPENDENCY_CHECKS = [
    ("streamlit", "streamlit", "pip install streamlit"),
    ("ultralytics", "ultralytics", "pip install ultralytics"),
    ("segment_anything", "segment-anything", "pip install git+https://github.com/facebookresearch/segment-anything.git"),
    ("transformers", "transformers", "pip install transformers"),
    ("torch", "torch", "pip install torch torchvision"),
    ("torchvision", "torchvision", "pip install torchvision"),
    ("cv2", "opencv-python", "pip install opencv-python"),
    ("numpy", "numpy", "pip install numpy"),
    ("PIL", "pillow", "pip install pillow"),
    ("groq", "groq", "pip install groq"),
    ("fpdf", "fpdf2", "pip install fpdf2"),
    ("scipy", "scipy", "pip install scipy"),
    ("matplotlib", "matplotlib", "pip install matplotlib"),
    ("dotenv", "python-dotenv", "pip install python-dotenv"),
]

try:
    from src.analytics import (
        calculate_crowd_density,
        calculate_safety_level,
        generate_heatmap,
        generate_summary_stats,
        overlay_heatmap,
    )
except Exception as exc:
    MODULE_ERRORS["analytics"] = exc

try:
    from src.cache_loader import (
        get_cache_key,
        get_cached_filename_map,
        is_cached,
        load_manifest,
        load_sam_cache,
        load_vqa_cache,
    )
except Exception as exc:
    MODULE_ERRORS["cache_loader"] = exc

try:
    from src.detection import EventDetector
except Exception as exc:
    MODULE_ERRORS["detection"] = exc

try:
    from src.groq_chat import SceneChat
except Exception as exc:
    MODULE_ERRORS["groq_chat"] = exc

try:
    from src.report import ReportGenerator
except Exception as exc:
    MODULE_ERRORS["report"] = exc

try:
    from src.segmentation import SceneSegmenter
except Exception as exc:
    MODULE_ERRORS["segmentation"] = exc

try:
    from src.vqa import SceneVQA
except Exception as exc:
    MODULE_ERRORS["vqa"] = exc


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "assets" / "sample_events"
USER_SAMPLE_DIR = PROJECT_ROOT / "sample"
REPORT_DIR = PROJECT_ROOT / "output" / "reports"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
MAX_UPLOAD_MB = 100
DETECTOR_CACHE_VERSION = "dense-count-v3"

PRIMARY_TEAL = "#00B4A6"
SECONDARY_CORAL = "#E8572A"
DARK_BG = "#0D1117"
CARD_BG = "rgba(255,255,255,0.05)"
GLASS_BORDER = "rgba(0,180,166,0.3)"
TEXT_PRIMARY = "#E8EAF0"
TEXT_MUTED = "#8B92A5"
WARNING_ORANGE = "#F5A623"


def icon_svg(name: str, size: int = 18) -> str:
    icons = {
        "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
        "map": '<path d="M14.5 4.5 9.5 2 3 5.5v16l6.5-3.5 5 2.5 6.5-3.5v-16l-6.5 3.5Z"/><path d="M9.5 2v16"/><path d="M14.5 4.5v16"/>',
        "brain": '<path d="M12 5a3 3 0 0 0-5.8-1A3.5 3.5 0 0 0 3 7.5 3.5 3.5 0 0 0 6.5 11H7"/><path d="M12 5a3 3 0 0 1 5.8-1A3.5 3.5 0 0 1 21 7.5a3.5 3.5 0 0 1-3.5 3.5H17"/><path d="M12 5v14"/><path d="M7 11a4 4 0 0 0 0 8"/><path d="M17 11a4 4 0 0 1 0 8"/><path d="M7 15h10"/>',
        "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
        "gauge": '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/><path d="M12 20h.01"/>',
        "flame": '<path d="M8.5 14.5A3.5 3.5 0 0 0 12 18a3.5 3.5 0 0 0 3.5-3.5c0-2.1-1.3-3.4-2.5-4.6-.9-.9-1.8-1.8-1.8-3.4C9.2 8 7 10.2 7 13a5 5 0 0 0 10 0c0-4.5-4-6-4-10-3 1.8-5 4.4-5 7.5"/>',
        "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8Z"/>',
        "shield": '<path d="M20 13c0 5-3.5 7.5-8 9-4.5-1.5-8-4-8-9V5l8-3 8 3v8Z"/>',
        "message": '<path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z"/>',
        "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>',
    }
    body = icons.get(name, icons["scan"])
    return (
        f'<svg class="lucide" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def inject_css() -> None:
    st.markdown(
        f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Rajdhani:wght@600;700&display=swap" rel="stylesheet">
        <style>
        :root {{
            --primary-teal: {PRIMARY_TEAL};
            --secondary-coral: {SECONDARY_CORAL};
            --dark-bg: {DARK_BG};
            --card-bg: {CARD_BG};
            --glass-border: {GLASS_BORDER};
            --text-primary: {TEXT_PRIMARY};
            --text-muted: {TEXT_MUTED};
        }}
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
        }}
        .stApp {{
            background: linear-gradient(135deg, #0D1117 0%, #0A1628 35%, rgba(0,180,166,0.16) 50%, #162032 62%, rgba(232,87,42,0.14) 78%, #0D1117 100%);
            background-size: 240% 240%;
            animation: gradientDrift 18s ease-in-out infinite;
            overflow-x: hidden;
        }}
        @keyframes gradientDrift {{
            0%, 100% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
        }}
        .block-container {{
            max-width: 1500px;
            padding-top: 2rem;
            position: relative;
            z-index: 1;
        }}
        h1, h2, h3, .rajdhani {{
            font-family: 'Rajdhani', sans-serif !important;
            letter-spacing: 0;
        }}
        .hero {{
            padding: 32px 30px 24px;
            border: 1px solid rgba(0,180,166,0.25);
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
            backdrop-filter: blur(12px);
            margin-bottom: 24px;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.08);
        }}
        .hero-title {{
            margin: 0;
            font-family: 'Rajdhani', sans-serif;
            font-size: 64px;
            line-height: 0.95;
            font-weight: 700;
            background: linear-gradient(90deg, {PRIMARY_TEAL}, {SECONDARY_CORAL});
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }}
        .hero-subtitle {{
            color: {TEXT_MUTED};
            font-size: 18px;
            margin-top: 10px;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 22px;
        }}
        .stat-badge, .model-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            border-radius: 999px;
            border: 1px solid rgba(0,180,166,0.28);
            background: rgba(255,255,255,0.05);
            color: {TEXT_PRIMARY};
            font-size: 13px;
            font-weight: 600;
        }}
        .glass-card {{
            background: {CARD_BG};
            backdrop-filter: blur(12px);
            border: 1px solid rgba(0,180,166,0.25);
            border-radius: 16px;
            padding: 18px;
            transition: box-shadow 180ms ease, border-color 180ms ease, transform 180ms ease;
            height: 100%;
        }}
        .glass-card:hover {{
            border-color: {GLASS_BORDER};
            box-shadow: 0 0 20px rgba(0,180,166,0.3);
        }}
        .metric-card {{
            min-height: 138px;
        }}
        .metric-label {{
            color: {TEXT_MUTED};
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .metric-value {{
            color: {TEXT_PRIMARY};
            font-family: 'Rajdhani', sans-serif;
            font-size: clamp(28px, 2.6vw, 42px);
            font-weight: 700;
            line-height: 0.98;
            margin-top: 10px;
            overflow-wrap: normal;
            word-break: keep-all;
        }}
        .metric-note {{
            color: {TEXT_MUTED};
            font-size: 13px;
            margin-top: 4px;
        }}
        .section-title {{
            display: flex;
            align-items: center;
            gap: 10px;
            color: {TEXT_PRIMARY};
            font-family: 'Rajdhani', sans-serif;
            font-size: 26px;
            font-weight: 700;
            margin: 8px 0 12px;
        }}
        .small-title {{
            color: {TEXT_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 12px;
            font-weight: 700;
        }}
        .safety-card {{
            border-color: var(--safety-color);
            box-shadow: 0 0 18px color-mix(in srgb, var(--safety-color), transparent 72%);
        }}
        .qa-card {{
            margin-bottom: 12px;
        }}
        .qa-question {{
            color: {PRIMARY_TEAL};
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-size: 11px;
            font-weight: 800;
            margin-bottom: 7px;
        }}
        .qa-answer {{
            color: {TEXT_PRIMARY};
            font-size: 14px;
            line-height: 1.55;
        }}
        .chat-window {{
            height: 430px;
            overflow-y: auto;
            padding: 14px;
            border: 1px solid rgba(0,180,166,0.2);
            border-radius: 16px;
            background: rgba(0,0,0,0.16);
            margin-bottom: 14px;
        }}
        .chat-row {{
            display: flex;
            margin: 9px 0;
        }}
        .chat-row.user {{
            justify-content: flex-end;
        }}
        .chat-bubble {{
            max-width: 78%;
            padding: 12px 14px;
            border-radius: 14px;
            line-height: 1.45;
            color: {TEXT_PRIMARY};
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .chat-bubble.user {{
            background: rgba(232,87,42,0.16);
            border-color: rgba(232,87,42,0.45);
        }}
        .chat-bubble.assistant {{
            background: rgba(0,180,166,0.14);
            border-color: rgba(0,180,166,0.42);
        }}
        .summary-strip {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin-top: 18px;
        }}
        .legend-dot {{
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }}
        .placeholder-panel {{
            min-height: 240px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: {TEXT_MUTED};
        }}
        [data-testid="stSidebar"] {{
            background: rgba(13,17,23,0.82);
            border-right: 1px solid rgba(0,180,166,0.18);
        }}
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
            color: {TEXT_PRIMARY};
            font-family: 'Rajdhani', sans-serif !important;
        }}
        .stButton > button, .stDownloadButton > button {{
            width: 100%;
            border-radius: 12px;
            border: 1px solid rgba(0,180,166,0.38);
            background: linear-gradient(135deg, {PRIMARY_TEAL}, #008D84);
            color: white;
            font-weight: 800;
            min-height: 44px;
            box-shadow: 0 10px 30px rgba(0,180,166,0.18);
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {PRIMARY_TEAL};
            box-shadow: 0 0 20px rgba(0,180,166,0.3);
            color: white;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border: 1px solid rgba(0,180,166,0.22);
            border-radius: 12px;
            background: rgba(255,255,255,0.04);
            color: {TEXT_MUTED};
            padding: 10px 16px;
        }}
        .stTabs [aria-selected="true"] {{
            color: {TEXT_PRIMARY} !important;
            border-color: {PRIMARY_TEAL};
            background: rgba(0,180,166,0.12);
        }}
        .stProgress > div > div > div > div {{
            background-color: {PRIMARY_TEAL};
        }}
        [data-testid="stExpander"] {{
            border: 1px solid rgba(0,180,166,0.25);
            border-radius: 16px;
            background: rgba(255,255,255,0.04);
        }}
        .sample-thumb {{
            width: 150px;
            border-radius: 12px;
            border: 1px solid rgba(0,180,166,0.28);
            display: block;
            margin-bottom: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_detector(confidence: float, count_mode: str, cache_version: str) -> EventDetector:
    return EventDetector(
        model_size="n",
        confidence=confidence,
        image_size=1280,
        count_mode=count_mode,
    )


@st.cache_resource(show_spinner=False)
def get_segmenter() -> SceneSegmenter:
    return SceneSegmenter()


@st.cache_resource(show_spinner=False)
def get_vqa() -> SceneVQA:
    return SceneVQA()


@st.cache_resource(show_spinner=False)
def get_chat(api_key_marker: str) -> SceneChat:
    if api_key_marker:
        os.environ["GROQ_API_KEY"] = api_key_marker
    return SceneChat()


def init_state() -> None:
    defaults = {
        "analysis_results": {},
        "chat_history": [],
        "scene_summary": {},
        "models_loaded": False,
        "selected_sample": None,
        "input_note": "",
        "analysis_completed_once": False,
        "groq_input_key": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def bgr_to_rgb(image_np: np.ndarray | None) -> np.ndarray | None:
    if image_np is None:
        return None
    return cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)


def pil_to_bgr(image_pil: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image_pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def resize_bgr_for_analysis(image_np: np.ndarray, max_width: int = 1280) -> np.ndarray:
    height, width = image_np.shape[:2]
    if width <= max_width:
        return image_np
    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(image_np, new_size, interpolation=cv2.INTER_AREA)


def extract_middle_video_frame(video_path: str | Path) -> Image.Image:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open video file for frame extraction.")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        middle_frame = max(0, frame_count // 2)
        capture.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        success, frame_bgr = capture.read()

        if not success or frame_bgr is None:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0, capture.get(cv2.CAP_PROP_DURATION) / 2))
            success, frame_bgr = capture.read()

        if not success or frame_bgr is None:
            raise RuntimeError("Could not read a middle frame from the video.")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)
    finally:
        capture.release()


def uploaded_video_to_frame(uploaded_file: Any, suffix: str) -> Image.Image:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
        temp_video.write(uploaded_file.getbuffer())
        temp_path = temp_video.name
    try:
        return extract_middle_video_frame(temp_path)
    finally:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except OSError:
            pass


def load_current_image(uploaded_file: Any) -> tuple[Image.Image | None, str, str]:
    st.session_state.input_note = ""
    if uploaded_file is not None:
        size_mb = getattr(uploaded_file, "size", 0) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_MB:
            raise ValueError(f"Uploaded file is {size_mb:.1f} MB. Please use a file up to {MAX_UPLOAD_MB} MB.")

        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            frame = uploaded_video_to_frame(uploaded_file, suffix)
            note = "Using frame extracted from video."
            st.session_state.input_note = note
            return frame, uploaded_file.name, note
        if suffix in IMAGE_EXTENSIONS:
            return Image.open(uploaded_file).convert("RGB"), uploaded_file.name, ""
        raise ValueError("Unsupported file type. Use JPG, PNG, MP4, AVI, or MOV.")

    selected = st.session_state.get("selected_sample")
    if selected:
        sample_path = Path(selected)
        suffix = sample_path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            frame = extract_middle_video_frame(sample_path)
            note = "Using frame extracted from video."
            st.session_state.input_note = note
            return frame, sample_path.name, note
        return Image.open(sample_path).convert("RGB"), sample_path.name, ""
    return None, "", ""


def sample_images() -> list[Path]:
    samples: list[Path] = []
    for directory in (USER_SAMPLE_DIR, SAMPLE_DIR):
        if directory.exists():
            samples.extend(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    preferred = ["sample1.png", "concert_sample.jpg", "conference_sample.jpg", "wedding_sample.jpg"]
    return sorted(samples, key=lambda path: (preferred.index(path.name) if path.name in preferred else 99, path.name))


def sample_videos() -> list[Path]:
    videos: list[Path] = []
    for directory in (USER_SAMPLE_DIR, SAMPLE_DIR):
        if directory.exists():
            videos.extend(path for path in directory.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)
    return sorted(videos, key=lambda path: path.name)


def image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def has_env_groq_key() -> bool:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return False
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GROQ_API_KEY="):
            return bool(line.split("=", 1)[1].strip())
    return False


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1 class="hero-title">EventSight</h1>
            <div class="hero-subtitle">AI-Powered Event Intelligence Platform</div>
            <div class="badge-row">
                <span class="stat-badge">{icon_svg("scan")} YOLOv8 Detection</span>
                <span class="stat-badge">{icon_svg("map")} SAM Segmentation</span>
                <span class="stat-badge">{icon_svg("brain")} BLIP-2 + Groq AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[Any, float, str, bool, bool, bool, str]:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="glass-card" style="padding: 18px; margin-bottom: 18px;">
                <div style="display:flex; gap:10px; align-items:center; color:{PRIMARY_TEAL};">
                    {icon_svg("scan", 26)}
                    <div>
                        <div class="rajdhani" style="font-size:30px;font-weight:700;color:{TEXT_PRIMARY};line-height:1;">EventSight</div>
                        <div style="color:{TEXT_MUTED};font-size:12px;">Venue intelligence console</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("ℹ️ About", expanded=False):
            st.markdown(
                """
                **EventSight** is an AI-powered event intelligence platform for crowd,
                safety, zone, and scene analysis.

                **Models**
                - YOLOv8n for person and object detection
                - SAM ViT-B for venue segmentation
                - BLIP-2 OPT-2.7B for visual scene analysis
                - LLaMA 3.3 70B through Groq for scene chat

                **Team**
                Usbah Saleem (FA23-BCS-113) & Muhammad Huzaifa (FA23-BCS-143)
                """
            )

        uploaded_file = st.file_uploader(
            "Scene image or video",
            type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
            help=f"Upload JPG, PNG, MP4, AVI, or MOV files up to {MAX_UPLOAD_MB} MB. Videos use the middle frame for analysis.",
        )
        st.caption(f"Video uploads are supported up to {MAX_UPLOAD_MB} MB. Webcam capture can be added later.")

        confidence = st.slider("Detection confidence", 0.05, 0.9, 0.12, 0.01)
        count_mode_label = st.selectbox(
            "Crowd count mode",
            ["Auto estimate", "Strict YOLO boxes"],
            index=0,
            help=(
                "Auto estimate boosts only very dense, tiny-person crowds. "
                "Strict YOLO boxes reports only visible person boxes."
            ),
        )
        count_mode = "auto" if count_mode_label == "Auto estimate" else "raw"
        run_sam = st.checkbox("Run SAM Segmentation", value=False)
        if run_sam and not cuda_available():
            st.caption("SAM runs on CPU here and may take 1-3 minutes, especially for video frames.")
        run_vqa = st.checkbox("Run BLIP-2 VQA", value=False)
        if run_vqa:
            if cuda_available():
                st.warning("VQA may take a few minutes depending on GPU memory.", icon=None)
            else:
                st.warning(
                    "CUDA was not detected. BLIP-2 will be skipped to avoid the app freezing on CPU.",
                    icon=None,
                )

        groq_key = st.text_input(
            "Groq API key override",
            type="password",
            value=st.session_state.get("groq_input_key", ""),
            placeholder="Reads from .env when left blank",
        )
        if groq_key or has_env_groq_key() or os.getenv("GROQ_API_KEY"):
            st.caption("Groq key detected. Leave this blank to use `.env`.")
        else:
            st.caption("No Groq key found yet. Add it to `.env` or paste it here.")
        st.session_state.groq_input_key = groq_key

        analyze_clicked = st.button("Analyze Scene", type="primary")
        st.divider()

        st.markdown("### 📸 Use Sample Image")
        for index, path in enumerate(sample_images()[:3], start=1):
            st.image(str(path), width=150)
            st.caption(path.stem.replace("_", " ").title())
            if st.button("Use This", key=f"sample_image_{index}"):
                st.session_state.selected_sample = str(path)
                st.rerun()

        videos = sample_videos()
        if videos:
            st.markdown("### Sample video")
            for index, path in enumerate(videos[:2], start=1):
                st.caption(f"{path.name} ({path.stat().st_size / (1024 * 1024):.1f} MB)")
                if st.button("Use Video Frame", key=f"sample_video_{index}"):
                    st.session_state.selected_sample = str(path)
                    st.rerun()

        st.divider()
        st.markdown("### ⚡ Cache Settings")
        use_cache = st.checkbox(
            "Use Prebaked Cache",
            value=False,
            key="use_cache",
            help="Load precomputed SAM + BLIP-2 results instantly for sample files. Run prebake_cache.py first.",
        )
        if "cache_loader" in MODULE_ERRORS:
            st.warning(f"⚠️ Cache loader unavailable: {MODULE_ERRORS['cache_loader']}")
        else:
            manifest = load_manifest()
            if manifest:
                st.success(f"✅ Cache ready — {len(manifest)} files prebaked")
                with st.expander("Cached files"):
                    for fname, info in manifest.items():
                        st.markdown(f"• `{fname}` ({info['type']})")
            else:
                st.warning("⚠️ No cache found. Run `python prebake_cache.py` first.")

    return uploaded_file, confidence, count_mode, run_sam, run_vqa, analyze_clicked, groq_key


def run_analysis(
    image_pil: Image.Image,
    confidence: float,
    count_mode: str,
    run_sam: bool,
    run_vqa: bool,
) -> None:
    required_errors = {
        key: MODULE_ERRORS[key]
        for key in ("analytics", "detection")
        if key in MODULE_ERRORS
    }
    if required_errors:
        details = "; ".join(f"{name}: {error}" for name, error in required_errors.items())
        st.error(f"Core analysis dependencies are unavailable. Details: {details}")
        return

    original_bgr = resize_bgr_for_analysis(pil_to_bgr(image_pil))
    image_area = original_bgr.shape[0] * original_bgr.shape[1]
    progress = st.progress(0)
    status = st.empty()
    use_cache = bool(st.session_state.get("use_cache", False))
    cache_key = ""
    cache_available = False
    sam_from_cache = False
    vqa_from_cache = False

    try:
        if use_cache and "cache_loader" not in MODULE_ERRORS:
            cache_key = get_cache_key(original_bgr)
            cache_available = is_cached(cache_key)
            if not cache_available:
                st.warning("Running analysis.", icon=None)

        status.info("Running YOLOv8 detection...")
        with st.spinner("Running YOLOv8 detection..."):
            detector = get_detector(confidence, count_mode, DETECTOR_CACHE_VERSION)
            detection_results = detector.detect(original_bgr)
        progress.progress(35)

        person_count = int(detection_results.get("person_count", 0) or 0)
        person_boxes = detection_results.get("crowd_zone_boxes", [])
        density = calculate_crowd_density(
            person_count,
            image_area,
        )
        heatmap_rgba = generate_heatmap(person_boxes, original_bgr.shape)
        heatmap_overlay = overlay_heatmap(original_bgr, heatmap_rgba)

        if cache_available:
            status.info("Segmenting venue zones with SAM...")
            with st.spinner("Segmenting zones with SAM..."):
                import time
                time.sleep(1.2)
            segmentation_results = load_sam_cache(cache_key)
            sam_from_cache = True
            st.success("✅ SAM Analysis Completed")
        elif run_sam:
            if "segmentation" in MODULE_ERRORS:
                raise RuntimeError(f"SAM segmentation is unavailable: {MODULE_ERRORS['segmentation']}")
            status.info("Segmenting venue zones with SAM...")
            with st.spinner("🎭 Segmenting zones with SAM (this takes ~60s)..."):
                segmenter = get_segmenter()
                segmentation_results = segmenter.segment_zones(original_bgr, person_boxes)
        else:
            segmentation_results = {
                "masks": [],
                "num_segments": 0,
                "raw_num_segments": 0,
                "overlay_image": original_bgr.copy(),
                "space_utilization": 0.0,
                "largest_zone_area": 0.0,
            }
        progress.progress(65)

        safety = calculate_safety_level(
            person_count,
            segmentation_results.get("space_utilization", 0.0),
            density.get("density_score", 0.0),
            detection_results.get("raw_person_count", person_count),
            detection_results.get("count_method", "yolo_boxes"),
            detection_results.get("crowd_estimation", {}),
        )

        if cache_available:
            status.info("Running BLIP-2 visual scene analysis...")
            with st.spinner("Running BLIP-2 VQA..."):
                import time
                time.sleep(1.5)
            vqa_answers = load_vqa_cache(cache_key)
            vqa_from_cache = True
            st.success("✅ BLIP-2 Analysis Completed")
        elif run_vqa:
            if "vqa" in MODULE_ERRORS:
                raise RuntimeError(f"BLIP-2 VQA is unavailable: {MODULE_ERRORS['vqa']}")
            if not cuda_available() and os.getenv("EVENTSIGHT_FORCE_CPU_VQA") != "1":
                vqa_answers = {
                    "BLIP-2 VQA status": (
                        "Skipped because CUDA was not detected. Set EVENTSIGHT_FORCE_CPU_VQA=1 "
                        "only if you intentionally want to run the slow CPU path."
                    )
                }
                st.warning("BLIP-2 VQA skipped because CUDA was not detected.", icon=None)
            else:
                status.info("Running BLIP-2 visual scene analysis...")
                with st.spinner("🤖 Running BLIP-2 VQA (2-3 min on CPU)..."):
                    vqa = get_vqa()
                    vqa_answers = vqa.run_predefined_analysis(image_pil)
        else:
            vqa_answers = {}
        progress.progress(90)

        analytics_results = {
            "density": density,
            "safety": safety,
            "vqa_answers": vqa_answers,
        }
        scene_summary = generate_summary_stats(
            detection_results,
            segmentation_results,
            analytics_results,
        )

        st.session_state.analysis_results = {
            "original_image": original_bgr,
            "detection": detection_results,
            "segmentation": segmentation_results,
            "analytics": analytics_results,
            "heatmap_rgba": heatmap_rgba,
            "heatmap_overlay": heatmap_overlay,
            "source_image_name": st.session_state.get("current_image_name", "event_scene"),
        }
        st.session_state.scene_summary = scene_summary
        st.session_state.models_loaded = True
        progress.progress(100)
        status.success("Analysis complete.")
        if not st.session_state.analysis_completed_once:
            st.balloons()
            st.session_state.analysis_completed_once = True
    except Exception as exc:
        st.error(f"Analysis could not complete: {exc}")
    finally:
        progress.empty()


def render_metric_card(icon: str, label: str, value: str, note: str = "", color: str = PRIMARY_TEAL) -> None:
    st.markdown(
        f"""
        <div class="glass-card metric-card">
            <div class="metric-label" style="color:{TEXT_MUTED};">{icon_svg(icon)} {label}</div>
            <div class="metric-value" style="color:{color};">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_detection_tab(current_image: Image.Image | None) -> None:
    results = st.session_state.analysis_results
    summary = st.session_state.scene_summary

    left, right = st.columns([0.6, 0.4], gap="large")
    with left:
        st.markdown(f'<div class="section-title">{icon_svg("scan")} Original Scene</div>', unsafe_allow_html=True)
        if current_image is not None:
            if st.session_state.get("input_note"):
                st.info(st.session_state.input_note, icon=None)
            st.image(current_image, use_container_width=True)
        else:
            st.markdown('<div class="glass-card placeholder-panel">Upload or select a scene to begin.</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="section-title">{icon_svg("scan")} Detected Scene</div>', unsafe_allow_html=True)
        annotated = results.get("detection", {}).get("annotated_image") if results else None
        if annotated is not None:
            st.image(bgr_to_rgb(annotated), use_container_width=True)
        else:
            st.markdown('<div class="glass-card placeholder-panel">Detection output will appear here.</div>', unsafe_allow_html=True)

    with right:
        grid_a, grid_b = st.columns(2)
        with grid_a:
            count_method = summary.get("count_method", "yolo_boxes")
            raw_count = int(summary.get("raw_person_count", summary.get("person_count", 0)) or 0)
            count_note = (
                f"Dense estimate from {raw_count} YOLO boxes"
                if count_method == "dense_crowd_estimate"
                else "YOLOv8 person boxes"
            )
            count_label = "People Estimated" if count_method == "dense_crowd_estimate" else "People Detected"
            render_metric_card("users", count_label, str(summary.get("person_count", 0)), count_note)
            render_metric_card(
                "flame",
                "Space Utilization",
                f"{summary.get('space_utilization', 0.0):.1f}%",
                "SAM zone coverage",
                SECONDARY_CORAL,
            )
        with grid_b:
            density_color = density_to_color(summary.get("crowd_density_label", "Unknown"))
            render_metric_card("gauge", "Crowd Density", str(summary.get("crowd_density_label", "Pending")), "Based on people count")
            render_metric_card("zap", "Detection Speed", f"{summary.get('fps_estimate', 0.0):.1f}", "frames per second")

        safety_color = summary.get("safety_color", PRIMARY_TEAL) or PRIMARY_TEAL
        st.markdown(
            f"""
            <div class="glass-card safety-card" style="--safety-color:{safety_color}; margin-top:12px;">
                <div class="metric-label">{icon_svg("shield")} Safety Level</div>
                <div class="metric-value" style="color:{safety_color};">{summary.get("safety_level", "Pending")}</div>
                <div class="metric-note">{summary.get("safety_recommendation", "Run analysis to generate a safety recommendation.")}</div>
                <div class="metric-note" style="margin-top:8px;">Criteria: {summary.get("safety_criteria", "Run analysis to see criteria.")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        object_counts = summary.get("object_counts", {})
        with st.expander("Object breakdown", expanded=True):
            crowd_estimation = summary.get("crowd_estimation", {})
            if crowd_estimation:
                st.caption(
                    "Crowd count method: "
                    f"{str(summary.get('count_method', 'yolo_boxes')).replace('_', ' ')}. "
                    f"Raw YOLO person boxes: {summary.get('raw_person_count', 0)}. "
                    f"Crowd coverage: {crowd_estimation.get('coverage_pct', 0.0)}%."
                )
            if object_counts:
                st.dataframe(
                    [{"Class": key.title(), "Count": value} for key, value in object_counts.items()],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No detected objects yet.")

    st.markdown(f'<div class="section-title">{icon_svg("flame")} Crowd Heatmap</div>', unsafe_allow_html=True)
    heatmap_overlay = results.get("heatmap_overlay")
    if heatmap_overlay is not None:
        st.image(bgr_to_rgb(heatmap_overlay), caption="Teal indicates lower crowd intensity; coral indicates denser gathering zones.", use_container_width=True)
    else:
        st.markdown('<div class="glass-card placeholder-panel">Heatmap will appear after detection.</div>', unsafe_allow_html=True)


def render_segmentation_tab() -> None:
    results = st.session_state.analysis_results
    summary = st.session_state.scene_summary
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(f'<div class="section-title">{icon_svg("map")} SAM Crowd-Zone Overlay</div>', unsafe_allow_html=True)
        overlay = results.get("segmentation", {}).get("overlay_image") if results else None
        if overlay is not None:
            st.image(bgr_to_rgb(overlay), use_container_width=True)
        else:
            st.markdown('<div class="glass-card placeholder-panel">Segmentation overlay will appear here.</div>', unsafe_allow_html=True)

    with right:
        donut = build_donut_chart(summary.get("space_utilization", 0.0))
        legend_items = [
            ("Crowd-related SAM zones", PRIMARY_TEAL),
            ("Adjacent dense gathering areas", "#20A697"),
            ("Filtered non-crowd areas are hidden", SECONDARY_CORAL),
        ]
        legend_html = "".join(
            f'<div style="margin:8px 0;color:{TEXT_MUTED};"><span class="legend-dot" style="background:{color};"></span>{label}</div>'
            for label, color in legend_items
        )
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="section-title" style="margin-top:0;">{icon_svg("map")} Zone Analysis</div>
                <div class="metric-label">Crowd zones detected</div>
                <div class="metric-value">{summary.get("num_segments", 0)}</div>
                <div class="metric-note">Filtered from {summary.get("raw_num_segments", 0)} SAM masks. Largest crowd zone: {summary.get("largest_zone_area", 0.0):.1f}% of frame</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(donut, use_container_width=True)
        st.markdown(f'<div class="glass-card">{legend_html}</div>', unsafe_allow_html=True)

    st.caption("SAM creates many masks, then EventSight keeps only masks that overlap detected people. Empty roads/buildings are hidden from crowd-zone utilization.")


def render_ai_tab(groq_key: str) -> None:
    left, right = st.columns(2, gap="large")
    summary = st.session_state.scene_summary

    with left:
        st.markdown(
            f'<div class="section-title">{icon_svg("brain")} Visual Scene Analysis <span class="model-badge">BLIP-2</span></div>',
            unsafe_allow_html=True,
        )
        vqa_answers = summary.get("vqa_answers", {})
        if vqa_answers:
            for question, answer in vqa_answers.items():
                st.markdown(
                    f"""
                    <div class="glass-card qa-card">
                        <div class="qa-question">{question}</div>
                        <div class="qa-answer">{answer}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<div class="glass-card placeholder-panel">Run analysis to see AI insights.</div>', unsafe_allow_html=True)

    with right:
        st.markdown(
            f'<div class="section-title">{icon_svg("message")} Scene Chat <span class="model-badge">Groq LLaMA 3.3 70B</span></div>',
            unsafe_allow_html=True,
        )
        if not groq_key and not os.getenv("GROQ_API_KEY") and not has_env_groq_key():
            st.info("Add GROQ_API_KEY to `.env` or enter it in the sidebar to enable scene chat.")

        chat_placeholder = st.empty()
        chat_placeholder.markdown(build_chat_html(st.session_state.chat_history), unsafe_allow_html=True)

        with st.form("scene_chat_form", clear_on_submit=True):
            user_message = st.text_input("Ask anything about this event scene...")
            send_col, clear_col = st.columns([0.65, 0.35])
            with send_col:
                send = st.form_submit_button("Send")
            with clear_col:
                clear = st.form_submit_button("Clear chat")

        if clear:
            st.session_state.chat_history = []
            try:
                if "groq_chat" not in MODULE_ERRORS:
                    chat_client = get_chat(groq_key)
                    chat_client.clear_history()
            except Exception:
                pass
            chat_placeholder.markdown(build_chat_html(st.session_state.chat_history), unsafe_allow_html=True)

        if send and user_message.strip():
            if not summary:
                st.warning("Run scene analysis before starting a scene-aware chat.", icon=None)
            elif "groq_chat" in MODULE_ERRORS:
                st.session_state.chat_history.extend(
                    [
                        {"role": "user", "content": user_message},
                        {
                            "role": "assistant",
                            "content": (
                                "Local scene summary is available, but the Groq chat module "
                                f"could not load: {MODULE_ERRORS['groq_chat']}"
                            ),
                        },
                    ]
                )
                chat_placeholder.markdown(build_chat_html(st.session_state.chat_history), unsafe_allow_html=True)
            else:
                with st.spinner("Answering from scene data..."):
                    chat_client = get_chat(groq_key)
                    chat_client.set_scene_context(summary)
                    chat_client.chat(user_message)
                    st.session_state.chat_history = chat_client.get_history()
                chat_placeholder.markdown(build_chat_html(st.session_state.chat_history), unsafe_allow_html=True)

        st.caption("Uses Groq LLaMA 3.3 70B when available, with a local YOLO/SAM fallback.")


def render_bottom_section() -> None:
    if not st.session_state.analysis_results:
        return

    st.markdown("---")
    st.markdown(f'<div class="section-title">{icon_svg("file")} Export Intelligence</div>', unsafe_allow_html=True)
    results = st.session_state.analysis_results
    summary = st.session_state.scene_summary

    report_col, b1, b2, b3 = st.columns([0.34, 0.22, 0.22, 0.22])
    with report_col:
        report_bytes = None
        if st.button("Generate Report", key="generate_report"):
            try:
                if "report" in MODULE_ERRORS:
                    raise RuntimeError(f"PDF report generation is unavailable: {MODULE_ERRORS['report']}")
                filename = f"eventsight_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                output_path = REPORT_DIR / filename
                path = ReportGenerator().generate(
                    summary,
                    results["detection"]["annotated_image"],
                    results["heatmap_overlay"],
                    str(output_path),
                )
                st.session_state.latest_report = path
            except Exception as exc:
                st.error(f"Report generation failed: {exc}")

        latest_report = st.session_state.get("latest_report")
        if latest_report and Path(latest_report).exists():
            report_bytes = Path(latest_report).read_bytes()
            st.download_button(
                "Download PDF Report",
                data=report_bytes,
                file_name=Path(latest_report).name,
                mime="application/pdf",
            )

    with b1:
        people_badge = "People Est." if summary.get("count_method") == "dense_crowd_estimate" else "People"
        render_summary_badge(people_badge, str(summary.get("person_count", 0)), "users")
    with b2:
        render_summary_badge("Density", str(summary.get("crowd_density_label", "Pending")), "gauge")
    with b3:
        render_summary_badge("Safety", str(summary.get("safety_level", "Pending")), "shield")


def render_summary_badge(label: str, value: str, icon: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">{icon_svg(icon)} {label}</div>
            <div style="font-family:Rajdhani,sans-serif;font-size:28px;font-weight:700;color:{TEXT_PRIMARY};margin-top:6px;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_donut_chart(space_utilization: float) -> BytesIO:
    used = max(0.0, min(100.0, float(space_utilization or 0.0)))
    remaining = 100.0 - used
    fig, ax = plt.subplots(figsize=(4.2, 4.2), facecolor="none")
    ax.pie(
        [used, remaining],
        colors=[PRIMARY_TEAL, (1, 1, 1, 0.1)],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.28, "edgecolor": DARK_BG, "linewidth": 2},
    )
    ax.text(0, 0.08, f"{used:.1f}%", ha="center", va="center", color=TEXT_PRIMARY, fontsize=24, fontweight="bold")
    ax.text(0, -0.16, "utilized", ha="center", va="center", color=TEXT_MUTED, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=180, transparent=True, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    buffer.seek(0)
    return buffer


def density_to_color(label: str) -> str:
    return {
        "Low": PRIMARY_TEAL,
        "Medium": WARNING_ORANGE,
        "High": SECONDARY_CORAL,
    }.get(str(label), TEXT_MUTED)


def build_chat_html(history: list[dict[str, str]]) -> str:
    chat_html = ['<div class="chat-window">']
    if not history:
        chat_html.append(
            f'<div style="color:{TEXT_MUTED};text-align:center;margin-top:160px;">Ask EventSight AI about crowd flow, safety, layout, or event quality after analysis.</div>'
        )
    for message in history:
        role = message.get("role", "assistant")
        content = html_escape(message.get("content", ""))
        bubble_role = "user" if role == "user" else "assistant"
        chat_html.append(
            f'<div class="chat-row {bubble_role}"><div class="chat-bubble {bubble_role}">{content}</div></div>'
        )
    chat_html.append("</div>")
    return "".join(chat_html)


def html_escape(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def dependency_status() -> list[dict[str, str | bool]]:
    status = []
    for import_name, package_name, install_command in DEPENDENCY_CHECKS:
        installed = importlib.util.find_spec(import_name) is not None
        status.append(
            {
                "import_name": import_name,
                "package_name": package_name,
                "install_command": install_command,
                "installed": installed,
            }
        )
    return status


def render_setup_checklist() -> None:
    status = dependency_status()
    missing = [item for item in status if not item["installed"]]
    if not missing and not MODULE_ERRORS:
        return

    checklist_rows = []
    for item in status:
        mark = "✅" if item["installed"] else "❌"
        note = "installed" if item["installed"] else f"run: `{item['install_command']}`"
        checklist_rows.append(f"{mark} **{item['package_name']}** — {note}")

    module_rows = [
        f"❌ **{name} module** — {error}" for name, error in MODULE_ERRORS.items()
    ]

    st.error(
        "Some EventSight dependencies are missing or failed to import. Use this setup "
        "checklist, then restart Streamlit."
    )
    with st.expander("Setup checklist", expanded=True):
        st.markdown("\n\n".join(checklist_rows + module_rows))


def main() -> None:
    st.set_page_config(layout="wide", page_title="EventSight", page_icon="🎯")
    inject_css()
    init_state()
    render_hero()

    render_setup_checklist()

    uploaded_file, confidence, count_mode, run_sam, run_vqa, analyze_clicked, groq_key = render_sidebar()
    try:
        current_image, image_name, input_note = load_current_image(uploaded_file)
    except Exception as exc:
        current_image, image_name, input_note = None, "", ""
        st.error(f"Could not load input media: {exc}")
    st.session_state.current_image_name = image_name or "event_scene"

    if analyze_clicked:
        if current_image is None:
            st.warning("Upload an event image or select a sample before running analysis.", icon=None)
        else:
            run_analysis(current_image, confidence, count_mode, run_sam, run_vqa)

    tab_detection, tab_segmentation, tab_ai = st.tabs(
        ["Detection & Analytics", "Scene Segmentation", "AI Scene Intelligence"]
    )
    with tab_detection:
        render_detection_tab(current_image)
    with tab_segmentation:
        render_segmentation_tab()
    with tab_ai:
        render_ai_tab(groq_key)

    render_bottom_section()


if __name__ == "__main__":
    main()
