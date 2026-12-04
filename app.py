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
        "Video Detection",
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

    col1, col2, col3 = st.columns(3)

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
            st.subheader("🎥 Video Detection")

            st.write(
                "Analyze road lanes "
                "in video footage."
            )

            st.button(
                "Start Video Detection",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Video Detection",)
            )

    with col3:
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

    source = st.radio(
        "Select Image Source",
        ["Upload Your Own Image", "Select a Sample Image"],
        horizontal=True
    )

    uploaded_file = None

    if source == "Upload Your Own Image":
        uploaded_file = st.file_uploader(
            "Upload a road image",
            type=["jpg", "jpeg", "png"]
        )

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

    if uploaded_file is not None:

        original = Image.open(uploaded_file)
        image_format = original.format
        image = original.convert("RGB")

        width, height = image.size
        file_size = uploaded_file.getbuffer().nbytes / 1024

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
            st.subheader("Detection Result")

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

        if st.button(
            "Run Lane Detection",
            type="primary",
            width="stretch"
        ):
            st.warning(
                "Lane detection algorithm is not connected yet."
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



# Video Detection Page
elif page == "Video Detection":

    st.title("Video Detection")
    st.caption("Analyze road lanes in video footage.")

    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4"]
    )

    if uploaded_video is not None:

        file_size = uploaded_video.size / (1024 * 1024)

        m1, m2, m3 = st.columns(3)

        m1.metric("File Size", f"{file_size:.2f} MB")
        m2.metric("Format", "MP4")
        m3.metric("Status", "Ready")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Video")
            st.video(uploaded_video)

        with col2:
            st.subheader("Processed Video")

            with st.container(border=True):
                st.header("Awaiting Analysis")
                st.caption(
                    "Processed video will appear here."
                )

        st.divider()

        if st.button(
            "Run Video Detection",
            type="primary",
            width="stretch"
        ):
            st.warning(
                "Video detection algorithm "
                "is not connected yet."
            )

        st.download_button(
            "Download Processed Video",
            data=b"",
            file_name="processed_video.mp4",
            disabled=True,
            width="stretch"
        )

    else:
        st.info(
            "Please upload a road video to get started."
        )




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

