from PIL import ImageOps
from io import BytesIO
from pathlib import Path
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="LaneVision",
    page_icon=Image.open("images/logo.webp"),
    layout="wide"
)

# Custom CSS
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
        "About Project"
    ],
    key="navigation"
)
  

st.sidebar.divider()
st.sidebar.caption("Image Processing Project")
st.sidebar.caption("Istanbul Okan University")


# Home Page
if page == "Home":

    left, right = st.columns([1, 1])

    with left:
        st.markdown("""
        <div class="hero">
            <p>COMPUTER VISION / ROAD ANALYSIS</p>
            <h1>Road Lane Detection</h1>
            <p>
                An intelligent image processing system
                for detecting road lanes and lane markings.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.image(
            "images/road1.jpg",
            width="stretch"
        )

    st.divider()


    st.subheader("System Features")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("🖼️ Image Detection")

            st.write(
                "Upload road images and "
                "detect lane markings."
            )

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

            st.write(
                "Explore the stages of "
                "the image processing pipeline."
            )

            st.button(
                "Explore Pipeline",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Processing Steps",)
            )

    st.divider()



    st.subheader("How It Works")

    st.write(
        "Upload Image → Image Preprocessing → "
        "Edge Detection → Lane Detection → Final Result"
    )


# Image Detection Page
elif page == "Image Detection":

    st.title("Image Detection")
    st.caption("Upload and analyze road images.")
    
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
        st.caption(
            "Run the complete lane detection pipeline automatically."
        )
    else:
        st.caption(
            "Select individual filters and customize their parameters."
        )

    st.divider()
    selected_filters = []

    st.markdown("### 02 · Image Source")
    st.caption("Choose one of the following options to start your analysis.")

    if "image_source" not in st.session_state:
        st.session_state.image_source = "Upload Your Own Image"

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
            st.caption("Explore our sample road image gallery.")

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

    if source == "Upload Your Own Image":
        uploaded_file = user_image   

    else:
        samples = {
            "Highway": "images/road1.jpg",
            "Sunset Road": "images/road2.jpg",
            "Curved Road": "images/road3.jpg",
            "Night Road": "images/road4.jpg",
            "Rainy Road": "images/road5.jpg",
            "Faded Lane Markings": "images/road6.jpg"
        }


        if st.session_state.get("selected_sample") not in samples:
            st.session_state.selected_sample = "Highway"

        descriptions = {
            "Highway": "Multi-lane highway • Cloudy weather",
            "Sunset Road": "Two-lane road • Sunset lighting",
            "Curved Road": "Curved road • Forest environment",
            "Night Road": "Night road • Low-light condition",
            "Rainy Road": "Rainy road • Wet surface",
            "Faded Lane Markings": "Faded lane markings • Urban road"
        }

        sample_items = list(samples.items())
        with st.expander("Sample Gallery", expanded=True):
            st.caption("Choose a road image to test the system.")
            for i in range(0, len(sample_items), 3):
                cols = st.columns(3)
                row_items = sample_items[i:i+3]

                for col, (name, path) in zip(cols, row_items):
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
                            st.caption(descriptions[name])

                            if st.button(
                                "✓ Selected" if st.session_state.selected_sample == name else "Select Image",
                                key=name,
                                width="stretch",
                                type="primary" if st.session_state.selected_sample == name else "secondary"
                            ):
                                st.session_state.selected_sample = name
                                st.rerun()

        selected_sample = st.session_state.selected_sample

        sample_path = Path(samples[selected_sample])

        if sample_path.exists():
            uploaded_file = BytesIO(sample_path.read_bytes())
        else:
            st.warning("Sample image not found.")

    st.divider()
    if processing_mode == "Custom Image Processing":

        st.markdown("### 03 · Filter Settings & Live Preview")
        st.caption(
            "Choose one or more filters. Each preview will show the individual filter effect."
        )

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

        if "Grayscale" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Grayscale Information", expanded=False):
                        st.write(
                            "Converts a color image into a grayscale image."
                        )

                        st.caption(
                            "This operation does not require adjustable parameters."
                        )
                with preview_col:
                    st.markdown("**Individual Filter Preview**")
                    st.caption("Upload or select an image first." if uploaded_file is None else "Preview not connected yet.")
                    st.html('<div style="border:1px dashed #475569;border-radius:8px;min-height:85px;display:flex;align-items:center;justify-content:center;color:#94A3B8;">{message}</div>')

        if "Gaussian Blur" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Gaussian Blur Settings", expanded=False):

                        gaussian_kernel = st.slider(
                            "Kernel Size",
                            min_value=3,
                            max_value=31,
                            value=5,
                            step=2
                        )

                        st.caption(
                            "Larger kernel sizes produce stronger smoothing."
                        )
                with preview_col:
                    st.markdown("**Individual Filter Preview**")
                    st.caption("Upload or select an image first." if uploaded_file is None else "Preview not connected yet.")
                    st.html('<div style="border:1px dashed #475569;border-radius:8px;min-height:85px;display:flex;align-items:center;justify-content:center;color:#94A3B8;">{message}</div>')

        if "Canny Edge Detection" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Canny Edge Detection Settings", expanded=False):

                        canny_low, canny_high = st.slider(
                            "Threshold Range",
                            min_value=0,
                            max_value=255,
                            value=(50, 150)
                        )

                        st.caption(
                            "Adjust the sensitivity of edge detection."
                        )
                with preview_col:
                    st.markdown("**Individual Filter Preview**")
                    st.caption("Upload or select an image first." if uploaded_file is None else "Preview not connected yet.")
                    st.html('<div style="border:1px dashed #475569;border-radius:8px;min-height:85px;display:flex;align-items:center;justify-content:center;color:#94A3B8;">{message}</div>')

        if "Region of Interest (ROI)" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("ROI Settings", expanded=False):

                        roi_height = st.slider(
                            "ROI Height (%)",
                            min_value=20,
                            max_value=80,
                            value=50,
                            step=1
                        )

                        st.caption(
                            "Adjust the road region to be analyzed."
                        )
                with preview_col:
                    st.markdown("**Individual Filter Preview**")
                    st.caption("Upload or select an image first." if uploaded_file is None else "Preview not connected yet.")
                    st.html('<div style="border:1px dashed #475569;border-radius:8px;min-height:85px;display:flex;align-items:center;justify-content:center;color:#94A3B8;">{message}</div>')

        if "Hough Transform" in selected_filters:
            with st.container(border=True):
                settings_col, preview_col = st.columns([3, 2], vertical_alignment="center")
                with settings_col:
                    with st.expander("Hough Transform Settings", expanded=False):

                        hough_threshold = st.slider(
                            "Detection Threshold",
                            min_value=10,
                            max_value=200,
                            value=50
                        )

                        min_line_length = st.slider(
                            "Minimum Line Length",
                            min_value=10,
                            max_value=200,
                            value=40
                        )

                        max_line_gap = st.slider(
                            "Maximum Line Gap",
                            min_value=0,
                            max_value=100,
                            value=20
                        )
                with preview_col:
                    st.markdown("**Individual Filter Preview**")
                    st.caption("Upload or select an image first." if uploaded_file is None else "Preview not connected yet.")
                    st.html('<div style="border:1px dashed #475569;border-radius:8px;min-height:85px;display:flex;align-items:center;justify-content:center;color:#94A3B8;">{message}</div>')

        if selected_filters:
            st.markdown("#### Selected Processing Pipeline")

            processing_order = [
                "Grayscale",
                "Gaussian Blur",
                "Canny Edge Detection",
                "Region of Interest (ROI)",
                "Hough Transform"
            ]

            ordered_filters = [
                step for step in processing_order
                if step in selected_filters
            ]

            pipeline = ["Original Image"] + ordered_filters
            pipeline.append("Processed Image")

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

            st.caption(
                f"{len(ordered_filters)} processing step(s) selected."
            )   
        st.divider()


    if uploaded_file is not None:

        original = Image.open(uploaded_file)
        image_format = original.format
        image = original.convert("RGB")

        width, height = image.size
        file_size = uploaded_file.getbuffer().nbytes / 1024

        st.markdown("### " + ("04" if processing_mode == "Custom Image Processing" else "03") + " · Analysis Results")
        # Image information
        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Resolution", f"{width} x {height}")
        m2.metric("File Size", f"{file_size:.1f} KB")
        m3.metric("Format", image_format)
        m4.metric("Status", "Ready")

        st.divider()

        # Image comparison
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, width="stretch")

        with col2:
            if processing_mode == "Automatic Lane Detection":
                st.subheader("Detection Result")
            else:
                st.subheader("Filtered Image")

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
                <p>Processed image will appear here.</p>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        if processing_mode == "Automatic Lane Detection":
            button_label = "Run Lane Detection"
        else:
            button_label = "Apply Selected Filters"

        if st.button(
            button_label,
            type="primary",
            width="stretch",
            disabled=(
                processing_mode == "Custom Image Processing"
                and not selected_filters
            )
        ):
            st.info(
                "Processing algorithm is not connected yet."
            )

        st.download_button(
            "Download Result",
            data=b"",
            file_name="lane_detection_result.png",
            disabled=True,
            width="stretch"
        )

    else:
        st.info("Please upload a road image to get started.")

# Processing Steps Page
elif page == "Processing Steps":

    st.title("Image Processing Pipeline")

    st.caption(
        "Explore how road images are transformed "
        "into lane detection results."
    )

    st.divider()

    steps = [
        ("01", "Original Image",
         "The original road image is used as input."),

        ("02", "Grayscale Conversion",
         "Converts the color image into grayscale."),

        ("03", "Gaussian Blur",
         "Reduces image noise and unwanted details."),

        ("04", "Canny Edge Detection",
         "Identifies edges and lane markings."),

        ("05", "Region of Interest",
         "Focuses on the relevant road area."),

        ("06", "Hough Transform",
         "Detects line segments in the image."),

        ("07", "Final Lane Detection",
         "Displays the detected road lane markings.")
    ]

    for number, title, description in steps:

        with st.container(border=True):

            col1, col2 = st.columns([1, 10])

            with col1:
                st.header(f":blue[{number}]")

            with col2:
                st.subheader(title)
                st.caption(description)

    st.divider()

    st.info(
        "Actual processing results will be available "
        "after algorithm integration."
    )


# About Project Page
elif page == "About Project":

    st.title("About Project")

    st.write("""
    Road Lane Detection is a computer vision
    project developed for the Image Processing course
    at Istanbul Okan University.
    """)

    st.subheader("Technologies")

    st.write("Python | OpenCV | Streamlit | Pillow")

