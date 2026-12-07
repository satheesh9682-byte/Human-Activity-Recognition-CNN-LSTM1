
import streamlit as st
import tempfile
import os
import matplotlib.pyplot as plt
import numpy as np

from predict import predict_video
from video_utils import sample_frames

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 Human Activity Recognition")
st.subheader("CNN-LSTM Based Activity Detection")

st.markdown("""
### Model Architecture
Video → Frame Extraction → MobileNetV2 CNN → LSTM → Prediction
""")

uploaded_file = st.file_uploader(
    "Upload Activity Video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file:
    st.video(uploaded_file)

    if st.button("🚀 Predict Activity", type="primary"):
        temp_path = None

        try:
            suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix
            ) as temp:
                temp.write(uploaded_file.getvalue())
                temp_path = temp.name

            with st.spinner("Analyzing video..."):
                frames = sample_frames(temp_path)
                result = predict_video(temp_path)

            st.success("Prediction Completed!")

            st.header("Extracted Video Frames")

            cols = st.columns(5)
            for i, frame in enumerate(frames):
                with cols[i % 5]:
                    st.image(
                        frame.astype(np.uint8),
                        caption=f"Frame {i+1}",
                        use_container_width=True
                    )

            st.header("Predicted Activity")
            st.title(result["activity"].upper())

            st.metric(
                "Model Confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.header("Activity Confidence Visualization")

            labels = list(result["all_scores"].keys())
            values = list(result["all_scores"].values())

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(labels, values)
            ax.set_ylabel("Confidence (%)")
            ax.set_xlabel("Activity")
            ax.set_ylim(0, 100)
            ax.set_title("Activity Prediction Scores")

            st.pyplot(fig)
            plt.close(fig)

            st.header("CNN-LSTM Processing Flow")
            st.info(
                "Video → Frame Sampling → MobileNetV2 "
                "→ LSTM → Softmax → Activity Prediction"
            )

        except Exception as error:
            st.error(str(error))

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
