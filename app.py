"""PPE Detection System: Streamlit app.

Upload a video (or pick a sample), and the app checks, about twice a second,
whether each person wears a safety vest, helmet, gloves, goggles and shoes.
At the end it shows a compliance summary you can download.
"""
import os
import re
import tempfile
import urllib.request
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import supervision as sv

from ppe_logic import (
    CLASS_NAMES, PPE_ICONS, PPE_ITEMS, ComplianceSummary, assign_ppe,
    frame_step, order_people, progress_fraction, status_markdown,
)

MODEL_PATH = os.getenv("PPE_MODEL_PATH", "yoloe-11l-seg-ppe.pt")
BASE_MODEL = os.getenv("PPE_BASE_MODEL", "yoloe-11l-seg.pt")
MOBILECLIP_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt"
SAMPLE_FOLDER_ID = os.getenv("PPE_SAMPLE_FOLDER_ID", "1qY_3KLuOiuwV-73tsSQIlL7V1IjcC_e6")

st.set_page_config(page_title="PPE Detection System", layout="wide")
st.title("PPE DETECTION SYSTEM 🦺🪖🧤🥽🥾")


@st.cache_resource(show_spinner="Preparing the PPE model (first run downloads weights)...")
def load_model():
    """Build the PPE model once (text prompts for our classes) and cache it."""
    from ultralytics import YOLOE

    if not os.path.exists(MODEL_PATH):
        if not os.path.exists("mobileclip_blt.pt"):
            urllib.request.urlretrieve(MOBILECLIP_URL, "mobileclip_blt.pt")
        model = YOLOE(BASE_MODEL)
        model.set_classes(CLASS_NAMES, model.get_text_pe(CLASS_NAMES))
        model.save(MODEL_PATH)
    return YOLOE(MODEL_PATH)


class PPEDetectionSystem:
    def __init__(self, model, confidence: float = 0.25, min_overlap: float = 0.75):
        self.model = model
        self.confidence = confidence
        self.min_overlap = min_overlap
        self.ppe_items = list(PPE_ITEMS)
        self.ppe_icons = PPE_ICONS
        self.color_annotator = sv.ColorAnnotator()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

    def process_frame(self, frame):
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections = sv.Detections.from_ultralytics(results[0])
        if len(detections) == 0:
            return frame, []

        names = [self.model.names[int(c)] for c in detections.class_id]
        people = order_people([detections.xyxy[i] for i, n in enumerate(names) if n == "person"])
        items = [(n, detections.xyxy[i]) for i, n in enumerate(names) if n != "person"]

        annotated = self.color_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
        labels = [f"{n} {c:.2f}" for n, c in zip(names, detections.confidence)]
        annotated = self.label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
        for pid, box in enumerate(people, 1):
            cv2.putText(annotated, f"Person {pid}", (int(box[0]), max(20, int(box[1]) - 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        return annotated, assign_ppe(people, items, self.min_overlap, self.ppe_items)


def setup_sample_videos():
    """Download the sample videos once. Returns (folder, names) or None."""
    video_dir = Path("sample_videos")
    if not video_dir.exists():
        try:
            import gdown

            with st.spinner("📥 Downloading sample videos from Google Drive..."):
                gdown.download_folder(id=SAMPLE_FOLDER_ID, output=str(video_dir), quiet=True, use_cookies=False)
        except Exception as e:  # network or Drive quota problems
            st.warning(f"Sample videos are not available right now ({e}). You can still upload a video.")
            return None
    files = sorted(video_dir.glob("sample_video_ppe_*.mp4"))
    names = sorted({re.sub(r"_annotated", "", f.stem) for f in files if "_annotated" not in f.stem})
    return video_dir, names


def save_upload(uploaded_file) -> str:
    """Save the upload once per file, keeping its real extension."""
    key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("upload_key") != key:
        old = st.session_state.get("upload_path")
        if old and os.path.exists(old):
            os.unlink(old)
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
        st.session_state.upload_key, st.session_state.upload_path = key, tmp.name
    return st.session_state.upload_path


def show_summary(summary: ComplianceSummary):
    st.subheader("📋 Compliance summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames analysed", summary.frames)
    c2.metric("People seen (all frames)", summary.person_detections)
    c3.metric("Frames with missing PPE", summary.frames_with_violation)
    if not summary.person_detections:
        st.info("No people were detected in the analysed frames.")
        return
    df = pd.DataFrame(summary.rows())
    df["item"] = df["item"].map(lambda i: f"{PPE_ICONS.get(i, '')} {i}")
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("People are not tracked between frames, so each analysed frame counts everyone in it again.")
    st.download_button("⬇️ Download timeline (CSV)", summary.timeline_csv(),
                       file_name="ppe_timeline.csv", mime="text/csv")


def main():
    with st.sidebar:
        st.header("⚙️ Settings")
        confidence = st.slider("Detection confidence", 0.05, 0.9, 0.25, 0.05,
                               help="Lower finds more items but adds false alarms.")
        min_overlap = st.slider("Gear must be inside the person box (%)", 50, 100, 75, 5) / 100
        samples_per_second = st.slider("Frames analysed per second", 0.5, 5.0, 2.0, 0.5)
        st.caption("⚠️ Demo version: a simplified model with basic PPE detection.")

    st.subheader("📹 Video Source Selection")
    source = st.radio("Choose video source:", ["Sample Videos", "Upload Video"], horizontal=True)

    video_path, annotated_path = None, None
    if source == "Sample Videos":
        samples = setup_sample_videos()
        if samples and samples[1]:
            video_dir, names = samples
            chosen = st.selectbox("Select a demo video:", names,
                                  format_func=lambda x: f"🎥 {x.replace('_', ' ').title()}")
            original = video_dir / f"{chosen}.mp4"
            annotated = video_dir / f"{chosen}_annotated.mp4"
            if original.exists():
                video_path = str(original.resolve())
                if annotated.exists():
                    annotated_path = str(annotated.resolve())
        elif samples is not None:
            st.warning("⚠️ No sample videos found.")
    else:
        uploaded = st.file_uploader("Upload video file", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            video_path = save_upload(uploaded)

    if not video_path:
        return

    if annotated_path:
        st.subheader("📺 Video Comparison")
        col1, col2 = st.columns(2)
        col1.markdown("**📹 Original Video**")
        col1.video(video_path)
        col2.markdown("**🎯 Detection Video**")
        col2.video(annotated_path)
    else:
        st.subheader("📹 Video Preview")
        st.video(video_path)

    st.subheader("🔍 Real-time PPE Analysis")
    if not st.button("🚀 Process Video", type="primary"):
        return

    try:
        detector = PPEDetectionSystem(load_model(), confidence, min_overlap)
        info = sv.VideoInfo.from_video_path(video_path)
        fps = info.fps or 25
        step = frame_step(fps, samples_per_second)
        st.info(f"📊 {fps} FPS, about {info.total_frames} frames; analysing every {step}th frame")

        col1, col2 = st.columns([2, 1])
        video_box, analysis_box = col1.empty(), col2.empty()
        progress = st.progress(0.0)
        summary = ComplianceSummary()

        for index, frame in enumerate(sv.get_video_frames_generator(video_path)):
            if index % step == 0:
                annotated_frame, results = detector.process_frame(frame)
                summary.add_frame(results, time_s=index / fps)
                video_box.image(annotated_frame, channels="BGR")
                analysis_box.markdown(status_markdown(results, detector.ppe_icons))
            progress.progress(progress_fraction(index, info.total_frames))

        progress.progress(1.0)
        st.success("✅ Video processing completed!")
        show_summary(summary)
    except Exception as e:
        st.error(f"❌ Error processing video: {e}")



if __name__ == "__main__":
    main()
