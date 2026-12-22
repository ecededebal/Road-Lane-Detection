"""
LaneVision - Streamlit user interface for the Road Lane & Runway Detection project
Image Processing Course - Istanbul Okan University
Ece Şahin & Ece Dedebal

Run:  streamlit run app.py
"""
import os
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our scripts are next to app.py
import lane_core as lc
import road1_straight
import road2_dual_carriageway
import road3_curve
import road4_night
import road5_night_wet_curve
import road6_rain
import runway1_approach
import runway2_helicopter
import runway3_dusk_lights
import runway4_fog_rain

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)                      # images/... paths work from anywhere

st.set_page_config(
    page_title="LaneVision",
    page_icon=Image.open("images/logo.webp"),
    layout="wide"
)

# ------------------------------------------------------------------
# Sample images: every photo has its own detection script (settings)
# ------------------------------------------------------------------
SAMPLES = {
    "Straight Road":       ("images/road1.jpg",   road1_straight,         "Road • Yellow + white lines • Daytime"),
    "Dual Carriageway":    ("images/road2.jpg",   road2_dual_carriageway, "Road • Photo from a bridge • 6 lane lines"),
    "Curved Road":         ("images/road3.jpg",   road3_curve,            "Road • Curve • Forest"),
    "Night Road":          ("images/road4.jpg",   road4_night,            "Road • Night • Street lights"),
    "Night, Wet Curve":    ("images/road5.jpg",   road5_night_wet_curve,  "Road • Night • Wet asphalt • Curve"),
    "Rainy Road":          ("images/road6.jpg",   road6_rain,             "Road • Rain • Photo from the roadside"),
    "Runway Approach":     ("images/runway1.jpg", runway1_approach,       "Runway • Approach from the air"),
    "Helicopter Cockpit":  ("images/runway2.jpg", runway2_helicopter,     "Runway • On the runway • Instrument panel"),
    "Runway at Dusk":      ("images/runway3.jpg", runway3_dusk_lights,    "Runway • Dusk • Runway lights on"),
    "Runway in Fog":       ("images/runway4.jpg", runway4_fog_rain,       "Runway • Fog • Rain drops • Taxiway line"),
}

STEP_INFO = {
    "1": ("Original Image", "The photo is resized to 960 px width so the same settings work for every image."),
    "2": ("Grayscale Conversion", "Edge detection only needs brightness, so the image is converted to gray."),
    "3": ("Gaussian Blur", "Small noise (asphalt texture, raindrops) is removed before edge detection."),
    "4": ("Canny Edge Detection", "Finds sudden brightness changes. Thresholds come from the road area, not the sky."),
    "5": ("Region of Interest", "Only the road / runway area is kept, everything else is ignored."),
    "6": ("Hough Transform", "Finds straight line segments; they are grouped and averaged into lane lines."),
    "7": ("Final Lane Detection", "Lane lines in red, lane area in green (runways: centerline yellow, stripes cyan)."),
}


def explain(title):
    """Short explanation for every step image (also the extra steps like 2b, 5b)."""
    t = title.lower()
    if "yellow" in t:
        return "Yellow mask (HLS): yellow color with strong saturation = yellow paint."
    if "white" in t:
        return "White mask (HLS): pixels brighter than most of the road = white paint."
    if "top-hat" in t or "tophat" in t or "paint" in t:
        return "Top-hat filter: keeps only thin bright things (paint), removes wide bright areas."
    if "clahe" in t:
        return "Grayscale + CLAHE: contrast is increased because the image is dark or foggy."
    if "vanishing" in t:
        return "Hough lines (blue) and the vanishing point (red dot) where they meet."
    if "seed" in t:
        return "Hough lines; the straight line is used as a start for the curve fitting."
    if t.startswith("5b"):
        return "Edges / paint pixels that are inside the region of interest."
    return STEP_INFO.get(title[:1], ("", ""))[1]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Detecting lanes...")
def run_detection(sample_name, image_bytes=None):
    """Runs the detection script of the chosen photo / settings.
    Returns (result image, {step name: image}).
    Every script gives its step images to lc.save_results(); here that function is
    replaced for a moment, so the steps are caught and nothing is written to disk."""
    path, module, _ = SAMPLES[sample_name]
    caught = {}

    def catch_steps(name, result, steps, *args, **kwargs):
        caught["steps"] = dict(sorted(steps.items()))

    tmp = None
    if image_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(image_bytes)
            tmp = f.name
    original_save = lc.save_results
    lc.save_results = catch_steps
    try:
        result = module.run(tmp or str(BASE_DIR / path))
    finally:
        lc.save_results = original_save
        if tmp:
            os.remove(tmp)
    if isinstance(result, tuple):          # newer scripts may return (result, steps)
        result = result[0]
    return result, caught.get("steps", {})


def to_png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def show_cv(img, **kw):
    """Shows an OpenCV image (BGR color or gray) in Streamlit."""
    if img.ndim == 2:
        st.image(img, **kw)
    else:
        st.image(img, channels="BGR", **kw)


def pil_to_bgr(pil_img):
    bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    return cv2.resize(bgr, (lc.WORK_WIDTH, int(h * lc.WORK_WIDTH / w)), interpolation=cv2.INTER_AREA)


# --- Custom Image Processing: one function per filter (simple, adjustable) ---
def f_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def f_blur(img, k):
    return cv2.GaussianBlur(img, (k, k), 0)


def f_canny(img, low, high):
    return cv2.Canny(img if img.ndim == 2 else f_gray(img), low, high)


def roi_polygon(shape, height_pct):
    h, w = shape[:2]
    top = int(h * (1 - height_pct / 100))
    return [np.array([(0, h), (int(0.42 * w), top), (int(0.58 * w), top), (w, h)], np.int32)]


def f_roi(img, height_pct):
    return lc.apply_roi(img, roi_polygon(img.shape, height_pct))


def f_hough(original, edges, threshold, min_len, max_gap):
    lines = lc.hough(edges, threshold=threshold, min_len=min_len, max_gap=max_gap)
    out = original.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 3, cv2.LINE_AA)
    return out, len(lines)


# ------------------------------------------------------------------
# Custom CSS (same design as before)
# ------------------------------------------------------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 3rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(135deg, #162032, #1E3A5F);
        padding: 40px;
        border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 30px;
    }

    .hero h1 {
        font-size: 48px;
        color: #F1F5F9;
        margin-bottom: 10px;
    }

    .hero p {
        font-size: 18px;
        color: #94A3B8;
    }

    .feature-card {
        background-color: #162032;
        border: 1px solid #334155;
        padding: 25px;
        border-radius: 12px;
        min-height: 180px;
    }

    .feature-card h3 {
        color: #60A5FA;
    }

    .feature-card p {
        color: #94A3B8;
    }
</style>
""", unsafe_allow_html=True)


st.sidebar.image("images/logo.webp", width="stretch")


if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"


def navigate_to(target):
    st.session_state.navigation = target


page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Image Detection",
        "Processing Steps",
        "Video",
        "About Project"
    ],
    key="navigation"
)

st.sidebar.divider()
st.sidebar.caption("Image Processing Project")
st.sidebar.caption("Istanbul Okan University")


# ==================================================================
# Home Page
# ==================================================================
if page == "Home":

    left, right = st.columns([1, 1])

    with left:
        st.markdown("""
        <div class="hero">
            <p>COMPUTER VISION / ROAD ANALYSIS</p>
            <h1>Road Lane Detection</h1>
            <p>
                A classical image processing system
                for detecting road lanes and runway markings.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        result, _ = run_detection("Straight Road")
        show_cv(result, width="stretch")

    st.divider()

    st.subheader("System Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.subheader("🖼️ Image Detection")
            st.write("Detect lanes on 6 roads and 4 runways, or upload your own image.")
            st.button(
                "Start Image Detection",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Image Detection",)
            )

    with col2:
        with st.container(border=True):
            st.subheader("⚙️ Processing Steps")
            st.write("See every stage of the pipeline on a real image.")
            st.button(
                "Explore Pipeline",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Processing Steps",)
            )

    with col3:
        with st.container(border=True):
            st.subheader("🎬 Video")
            st.write("Watch lane detection on a highway dashcam video.")
            st.button(
                "Open Video",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Video",)
            )

    st.divider()

    st.subheader("How It Works")
    st.write(
        "Original Image → Grayscale → Gaussian Blur → Canny Edge Detection → "
        "Region of Interest → Hough Transform → Final Result"
    )

    st.subheader("Results")
    r1, r2 = st.columns(2)
    with r1:
        if Path("results/all_results.jpg").exists():
            st.image("results/all_results.jpg", caption="Roads", width="stretch")
    with r2:
        if Path("results/all_runway_results.jpg").exists():
            st.image("results/all_runway_results.jpg", caption="Runways", width="stretch")


# ==================================================================
# Image Detection Page
# ==================================================================
elif page == "Image Detection":

    st.title("Image Detection")
    st.caption("Upload and analyze road and runway images.")

    st.markdown("### 01 · Processing Mode")
    st.caption("Choose how you want to analyze your image.")

    processing_mode = st.segmented_control(
        "Processing Mode",
        options=[
            "Automatic Lane Detection",
            "Custom Image Processing"
        ],
        default="Automatic Lane Detection",
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch"
    )

    if processing_mode is None:
        processing_mode = "Automatic Lane Detection"

    if processing_mode == "Automatic Lane Detection":
        st.caption("Run the complete lane detection pipeline automatically.")
    else:
        st.caption("Select individual filters and customize their parameters.")

    st.divider()
    selected_filters = []

    st.markdown("### 02 · Image Source")
    st.caption("Choose one of the following options to start your analysis.")

    if "image_source" not in st.session_state:
        st.session_state.image_source = "Select a Sample Image"

    upload_col, or_col, sample_col = st.columns(
        [5, 1, 5],
        vertical_alignment="center"
    )

    with upload_col:
        with st.container(border=True, height=220):
            st.markdown("#### 📤 Upload Your Image")
            st.caption("Use a road image from your device.")

            user_image = st.file_uploader(
                "Upload a road image",
                type=["jpg", "jpeg", "png"],
                key="road_image_upload",
                label_visibility="collapsed",
                on_change=lambda: st.session_state.update(
                    image_source="Upload Your Own Image"
                )
            )

    with or_col:
        st.markdown(
            """
            <div style="text-align:center;
                        color:#94A3B8;
                        font-size:20px;
                        font-weight:700;">
                OR
            </div>
            """,
            unsafe_allow_html=True
        )

    with sample_col:
        with st.container(border=True, height=220):
            st.markdown("#### 🖼️ Use a Sample Image")
            st.caption("Explore our sample road and runway gallery.")

            st.button(
                "Sample Gallery",
                key="choose_sample",
                width="stretch",
                type="primary" if st.session_state.image_source == "Select a Sample Image" else "secondary",
                on_click=lambda: st.session_state.update(
                    image_source="Select a Sample Image"
                )
            )

    source = st.session_state.image_source
    uploaded_file = None
    upload_bytes = None                     # only for uploaded images

    if st.session_state.get("selected_sample") not in SAMPLES:
        st.session_state.selected_sample = "Straight Road"

    if source == "Upload Your Own Image":
        uploaded_file = user_image
        if uploaded_file is not None:
            upload_bytes = uploaded_file.getvalue()
            st.markdown("#### Detection settings")
            st.caption(
                "Every sample photo has its own settings (ROI, thresholds). "
                "Choose the sample that looks most like your image."
            )
            st.session_state.selected_sample = st.selectbox(
                "Use the settings of",
                list(SAMPLES),
                index=list(SAMPLES).index(st.session_state.selected_sample),
            )

    else:
        sample_items = list(SAMPLES.items())
        with st.expander("Sample Gallery", expanded=True):
            st.caption("Choose a road or runway image to test the system.")
            for i in range(0, len(sample_items), 3):
                cols = st.columns(3)
                row_items = sample_items[i:i + 3]

                for col, (name, (path, _, description)) in zip(cols, row_items):
                    with col:
                        with st.container(border=True):
                            if Path(path).exists():
                                preview = Image.open(path).convert("RGB")
                                preview = ImageOps.pad(
                                    preview,
                                    (600, 350),
                                    color="#0E1521",
                                    centering=(0.5, 0.5)
                                )
                                st.image(preview, width="stretch")

                            st.markdown(f"**{name}**")
                            st.caption(description)

                            if st.button(
                                "✓ Selected" if st.session_state.selected_sample == name else "Select Image",
                                key=name,
                                width="stretch",
                                type="primary" if st.session_state.selected_sample == name else "secondary"
                            ):
                                st.session_state.selected_sample = name
                                st.rerun()

        sample_path = Path(SAMPLES[st.session_state.selected_sample][0])
        if sample_path.exists():
            uploaded_file = BytesIO(sample_path.read_bytes())
        else:
            st.warning("Sample image not found.")

    # the chosen image as an OpenCV image (960 px wide, like in the scripts)
    original_bgr = None
    if uploaded_file is not None:
        original_pil = Image.open(uploaded_file)
        original_bgr = pil_to_bgr(original_pil)

    st.divider()

    # ---------------- Custom Image Processing: filters with live previews ----------------
    if processing_mode == "Custom Image Processing":

        st.markdown("### 03 · Filter Settings & Live Preview")
        st.caption("Choose one or more filters. Each preview shows the individual filter effect.")

        selected_filters = st.multiselect(
            "Select Processing Steps",
            [
                "Grayscale",
                "Gaussian Blur",
                "Canny Edge Detection",
                "Region of Interest (ROI)",
                "Hough Transform"
            ],
            placeholder="Select your filters...",
            label_visibility="collapsed"
        )

        # default values (used when a filter is not open)
        gaussian_kernel, canny_low, canny_high, roi_height = 5, 50, 150, 50
        hough_threshold, min_line_length, max_line_gap = 50, 40, 20

        def preview_box(img):
            st.markdown("**Individual Filter Preview**")
            if img is None:
                st.caption("Upload or select an image first.")
            else:
                show_cv(img, width="stretch")

        if "Grayscale" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Grayscale Information", expanded=False):
                        st.write("Converts a color image into a grayscale image.")
                        st.caption("This operation does not require adjustable parameters.")
                with preview_col:
                    preview_box(None if original_bgr is None else f_gray(original_bgr))

        if "Gaussian Blur" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Gaussian Blur Settings", expanded=True):
                        gaussian_kernel = st.slider("Kernel Size", min_value=3, max_value=31, value=5, step=2)
                        st.caption("Larger kernel sizes produce stronger smoothing.")
                with preview_col:
                    preview_box(None if original_bgr is None else f_blur(original_bgr, gaussian_kernel))

        if "Canny Edge Detection" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Canny Edge Detection Settings", expanded=True):
                        canny_low, canny_high = st.slider("Threshold Range", min_value=0, max_value=255,
                                                          value=(50, 150))
                        st.caption("Adjust the sensitivity of edge detection.")
                with preview_col:
                    preview_box(None if original_bgr is None else f_canny(original_bgr, canny_low, canny_high))

        if "Region of Interest (ROI)" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("ROI Settings", expanded=True):
                        roi_height = st.slider("ROI Height (%)", min_value=20, max_value=80, value=50, step=1)
                        st.caption("Adjust the road region to be analyzed (from the bottom of the image).")
                with preview_col:
                    if original_bgr is None:
                        preview_box(None)
                    else:
                        preview_box(lc.draw_roi(original_bgr, roi_polygon(original_bgr.shape, roi_height)))

        if "Hough Transform" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Hough Transform Settings", expanded=True):
                        hough_threshold = st.slider("Detection Threshold", min_value=10, max_value=200, value=50)
                        min_line_length = st.slider("Minimum Line Length", min_value=10, max_value=200, value=40)
                        max_line_gap = st.slider("Maximum Line Gap", min_value=0, max_value=100, value=20)
                with preview_col:
                    if original_bgr is None:
                        preview_box(None)
                    else:
                        e = f_canny(f_blur(original_bgr, 5), 50, 150)
                        preview_box(f_hough(original_bgr, e, hough_threshold, min_line_length, max_line_gap)[0])

        if selected_filters:
            st.markdown("#### Selected Processing Pipeline")

            processing_order = [
                "Grayscale",
                "Gaussian Blur",
                "Canny Edge Detection",
                "Region of Interest (ROI)",
                "Hough Transform"
            ]
            ordered_filters = [step for step in processing_order if step in selected_filters]

            pipeline = ["Original Image"] + ordered_filters + ["Processed Image"]

            pipeline_html = """
            <div style="
                display:flex;
                align-items:center;
                justify-content:center;
                flex-wrap:wrap;
                gap:10px;
                padding:20px;
                background:#111827;
                border:1px solid #334155;
                border-radius:12px;
            ">
            """
            for i, step in enumerate(pipeline):
                pipeline_html += f"""
                <div style="
                    background:#172E4B;
                    border:1px solid #3B82F6;
                    color:#E2E8F0;
                    padding:12px 16px;
                    border-radius:8px;
                    font-size:14px;
                    font-weight:600;
                    text-align:center;
                ">
                    {step}
                </div>
                """
                if i < len(pipeline) - 1:
                    pipeline_html += """
                    <span style="
                        color:#60A5FA;
                        font-size:22px;
                    ">→</span>
                    """
            pipeline_html += "</div>"
            st.html(pipeline_html)
            st.caption(f"{len(ordered_filters)} processing step(s) selected.")
        st.divider()

    # ---------------- Analysis results ----------------
    if uploaded_file is not None:

        width, height = original_pil.size
        file_size = uploaded_file.getbuffer().nbytes / 1024

        st.markdown("### " + ("04" if processing_mode == "Custom Image Processing" else "03") + " · Analysis Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Resolution", f"{width} x {height}")
        m2.metric("File Size", f"{file_size:.1f} KB")
        m3.metric("Format", original_pil.format or "-")
        m4.metric("Settings", st.session_state.selected_sample)

        st.divider()

        if processing_mode == "Automatic Lane Detection":
            button_label = "Run Lane Detection"
        else:
            button_label = "Apply Selected Filters"

        run_clicked = st.button(
            button_label,
            type="primary",
            width="stretch",
            disabled=(processing_mode == "Custom Image Processing" and not selected_filters)
        )
        if run_clicked:
            st.session_state.has_run = True

        result_img, steps = None, None
        if st.session_state.get("has_run"):
            if processing_mode == "Automatic Lane Detection":
                result_img, steps = run_detection(st.session_state.selected_sample, upload_bytes)
            elif selected_filters:
                # apply the selected filters one after another
                current = original_bgr
                n_lines = None
                for step in ordered_filters:
                    if step == "Grayscale":
                        current = f_gray(current)
                    elif step == "Gaussian Blur":
                        current = f_blur(current, gaussian_kernel)
                    elif step == "Canny Edge Detection":
                        current = f_canny(current, canny_low, canny_high)
                    elif step == "Region of Interest (ROI)":
                        current = f_roi(current, roi_height)
                    elif step == "Hough Transform":
                        edges = current if (current.ndim == 2 and "Canny Edge Detection" in ordered_filters) \
                            else f_canny(current, canny_low, canny_high)
                        current, n_lines = f_hough(original_bgr, edges, hough_threshold,
                                                   min_line_length, max_line_gap)
                result_img = current

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            show_cv(original_bgr, width="stretch")

        with col2:
            st.subheader("Detection Result" if processing_mode == "Automatic Lane Detection" else "Filtered Image")
            if result_img is None:
                st.markdown("""
                <div style="
                    background-color: #162032;
                    border: 1px dashed #475569;
                    border-radius: 12px;
                    padding: 80px 20px;
                    text-align: center;
                    color: #94A3B8;
                ">
                    <h3>Awaiting Analysis</h3>
                    <p>Press the button above to process the image.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                show_cv(result_img, width="stretch")

        st.download_button(
            "Download Result",
            data=to_png_bytes(result_img) if result_img is not None else b"",
            file_name="lane_detection_result.png",
            mime="image/png",
            disabled=result_img is None,
            width="stretch"
        )

        # all steps of the automatic detection
        if steps:
            st.divider()
            st.markdown("### Every Step of the Detection")
            module_doc = (SAMPLES[st.session_state.selected_sample][1].__doc__ or "").strip()
            with st.expander("Problem and solution for this image", expanded=False):
                st.text(module_doc)
            names = list(steps)
            for i in range(0, len(names), 3):
                cols = st.columns(3)
                for col, name in zip(cols, names[i:i + 3]):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{name}**")
                            show_cv(steps[name], width="stretch")
                            st.caption(explain(name))

    else:
        st.info("Please upload a road image to get started.")


# ==================================================================
# Processing Steps Page
# ==================================================================
elif page == "Processing Steps":

    st.title("Image Processing Pipeline")
    st.caption("Explore how road images are transformed into lane detection results.")

    example = st.selectbox("Show the steps on", list(SAMPLES), index=0)
    _, steps = run_detection(example)

    st.divider()

    for number, (title, description) in STEP_INFO.items():
        # the step image(s) of this number, e.g. "2 Grayscale" and "2b Yellow mask"
        main = [k for k in steps if k.startswith(number + " ")]
        extra = [k for k in steps if k.startswith(number) and k not in main]

        with st.container(border=True):
            col1, col2, col3 = st.columns([1, 5, 5], vertical_alignment="center")
            with col1:
                st.header(f":blue[0{number}]")
            with col2:
                st.subheader(title)
                st.caption(description)
                for k in extra:
                    st.caption(f"**Extra · {k}:** {explain(k)}")
            with col3:
                if main:
                    show_cv(steps[main[0]], width="stretch")
                for k in extra:
                    show_cv(steps[k], caption=k, width="stretch")


# ==================================================================
# Video Page
# ==================================================================
elif page == "Video":

    st.title("Video Lane Detection")
    st.caption("Highway dashcam video (34 s). The same steps run on every frame, "
               "with smoothing over time.")

    video_path = BASE_DIR / "videos" / "highway.mp4"
    if not video_path.exists():
        st.warning("videos/highway.mp4 not found.")
    else:
        import road_video as rv

        c1, c2 = st.columns(2)
        with c1:
            speed = st.select_slider("Speed", options=["Slow", "Normal", "Fast"], value="Normal")
        with c2:
            show_hough = st.toggle("Show the Hough step (small window)", value=True)

        if st.button("▶ Play Video", type="primary", width="stretch"):
            delay = {"Slow": 0.08, "Normal": 0.03, "Fast": 0.0}[speed]
            frame_box = st.empty()
            info = st.empty()
            cap = cv2.VideoCapture(str(video_path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            L, R = rv.SmoothLine(), rv.SmoothLine()
            polys, i, found = None, 0, 0
            progress = st.progress(0.0)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != lc.WORK_WIDTH:
                    frame = cv2.resize(frame, (lc.WORK_WIDTH, int(frame.shape[0] * lc.WORK_WIDTH / frame.shape[1])))
                h, w = frame.shape[:2]
                if polys is None:
                    polys = lc.roi_polygons(frame, rv.ROI)
                left_new, right_new, fsteps = rv.frame_lines(frame, polys)
                y_ref = int(rv.Y_BOTTOM * h)
                left_ab, right_ab = L.update(left_new, y_ref), R.update(right_new, y_ref)
                found += left_new is not None and right_new is not None
                out = rv.draw(frame, left_ab, right_ab, h, polys)
                if show_hough:
                    pip = cv2.resize(fsteps["6 Hough"], (w // 4, h // 4))
                    out[10:10 + h // 4, w - w // 4 - 10:w - 10] = pip
                frame_box.image(out, channels="BGR", width="stretch")
                i += 1
                progress.progress(min(1.0, i / max(1, n)))
                if delay:
                    time.sleep(delay)
            cap.release()
            info.success(f"{i} frames processed. Both lane lines found directly in "
                         f"{found} frames ({100 * found / max(1, i):.0f}%).")
        else:
            if Path("results/road_video_frame_steps.jpg").exists():
                st.image("results/road_video_frame_steps.jpg",
                         caption="Steps of one video frame", width="stretch")


# ==================================================================
# About Project Page
# ==================================================================
elif page == "About Project":

    st.title("About Project")

    st.write("""
    Road Lane Detection is a computer vision project developed for the
    Image Processing course at Istanbul Okan University.

    We detect lane lines on roads and markings on airport runways using only
    classical image processing (no deep learning). Each test photo has its own
    script, because photos with different conditions (night, rain, fog, curves,
    different camera angles) need different settings.
    """)

    st.subheader("What we detect")
    st.write("""
    - **6 roads:** straight, dual carriageway, curve, night, night + wet, rain
    - **4 runways:** approach from the air, helicopter cockpit, dusk with lights, fog
    - **1 video:** highway dashcam video
    """)

    st.subheader("Techniques")
    st.write("""
    Grayscale · Gaussian Blur · Canny · Region of Interest · Hough Transform ·
    HLS color masks · Top-hat morphology · CLAHE · Curve fitting · Line clustering ·
    Vanishing point · Smoothing over time (video)
    """)

    st.subheader("Technologies")
    st.write("Python | OpenCV | NumPy | Streamlit | Pillow")

    st.subheader("Team")
    st.write("Ece Şahin · Ece Dedebal")
