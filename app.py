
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


st.sidebar.image("images/logo.webp", use_container_width=True)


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
            use_container_width=True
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
                use_container_width=True,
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
                use_container_width=True,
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
                use_container_width=True,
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

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        original = Image.open(uploaded_file)
        image_format = original.format
        image = original.convert("RGB")

        width, height = image.size
        file_size = uploaded_file.size / 1024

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
            st.image(image, use_container_width=True)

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
            use_container_width=True
        ):
            st.warning(
                "Lane detection algorithm is not connected yet."
            )

        st.download_button(
            "Download Result",
            data=b"",
            file_name="lane_detection_result.png",
            disabled=True,
            use_container_width=True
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
            use_container_width=True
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
            use_container_width=True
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

