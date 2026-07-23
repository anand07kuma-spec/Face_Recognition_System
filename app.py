import streamlit as st
from deepface import DeepFace
from PIL import Image
import tempfile
import cv2
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av
@st.cache_resource
def load_model():
    return True


class VideoProcessor(VideoTransformerBase):

    def transform(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40,40)
        )

        for (x,y,w,h) in faces:

            cv2.rectangle(
                img,
                (x,y),
                (x+w,y+h),
                (0,255,0),
                2
            )

            cv2.putText(
                img,
                "Face",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

        return img

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="🧑",
    layout="wide"
    
)

load_model()


# ---------------- CSS ----------------
st.markdown("""
<style>

.result-card{
    background:#1E1E1E;
    border:2px solid #2E86DE;
    border-radius:15px;
    padding:25px;
    color:white;
    box-shadow:0px 0px 10px rgba(0,0,0,0.3);
    margin-bottom:20px;
}

.result-card h2{
    color:#00C8FF;
    text-align:center;
}

.result-item{
    font-size:22px;
    margin-top:12px;
}

.confidence{
    color:#BDBDBD;
    margin-left:30px;
    font-size:17px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Title ----------------
st.title("🧑 Face Recognition System")
st.markdown("### Upload an image to detect and analyze faces.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


st.divider()

st.header("🔐 Face Verification")

col1, col2 = st.columns(2)

with col1:
    img1 = st.file_uploader(
        "Upload First Image",
        type=["jpg", "jpeg", "png"],
        key="img1"
    )

with col2:
    img2 = st.file_uploader(
        "Upload Second Image",
        type=["jpg", "jpeg", "png"],
        key="img2"
    )

# ================= Face Verification =================

    if img1 and img2:

      with st.spinner("🔍 Verifying Faces..."):

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f1:
            f1.write(img1.read())
            img1_path = f1.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f2:
            f2.write(img2.read())
            img2_path = f2.name

        try:
            verify = DeepFace.verify(
                img1_path=img1_path,
                img2_path=img2_path,
                detector_backend="retinaface",
                enforce_detection=False,
                silent=True
            )

            distance = verify["distance"]
            match = max(0, (1 - distance) * 100)

            col1, col2 = st.columns(2)

            with col1:
               st.metric("🎯 Match", f"{match:.2f}%")

            with col2:
               st.metric("📏 Distance", f"{distance:.4f}")

            if verify["verified"]:
                st.success("✅ Same Person")
            else:
                st.error("❌ Different Person")

            st.write(f"**Distance:** {verify['distance']:.4f}")
            st.write(f"**Threshold:** {verify['threshold']:.4f}")

        except Exception as e:
            st.error(e)    


if uploaded_file:

    left, right = st.columns([1,1])

    with left:

        image = Image.open(uploaded_file)

        image.thumbnail((700,700))

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            image.save(temp_file.name)
            image_path = temp_file.name

    with right:

      with st.spinner("🔍 Analyzing image... Please wait..."):

        try:

            result = DeepFace.analyze(
                img_path=image_path,
                actions=["age","gender","emotion"],
                detector_backend="retinaface",
                enforce_detection=False,
                silent=True
            )

            if not isinstance(result,list):
                result=[result]

            img=cv2.imread(image_path)

    # -------- Draw Bounding Boxes --------

            for i, face in enumerate(result):

                region = face["region"]

                x = region["x"]
                y = region["y"]
                w = region["w"]
                h = region["h"]

                cv2.rectangle(
                    img,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    img,
                    f"Face {i+1}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            with left:
               st.image(
                  img,
                  caption="Detected Faces",
                  use_container_width=True
                )

            st.success(f"✅ {len(result)} Face(s) Detected")

            # -------- Result Cards --------

            for i, face in enumerate(result):

                gender = face["dominant_gender"]
                emotion = face["dominant_emotion"]
                age = face["age"]

                gender_conf = face["gender"][gender]
                emotion_conf = face["emotion"][emotion]

                st.markdown(f"""
                <div class="result-card">

                <h2>👤 Face {i+1}</h2>

                <div class="result-item">
                🎂 <b>Age :</b> {age}
                </div>

                <div class="result-item">
                👨 <b>Gender :</b> {gender}
                </div>

                <div class="confidence">
                Confidence : {gender_conf:.2f}%
                </div>

                <br>

                <div class="result-item">
                😊 <b>Emotion :</b> {emotion}
                </div>

                <div class="confidence">
                Confidence : {emotion_conf:.2f}%
                </div>

                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Error : {e}")

st.divider()

st.header("🎥 Live Face Detection")

webrtc_streamer(
    key="camera",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    }
)    