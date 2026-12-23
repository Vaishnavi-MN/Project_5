
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import plotly.express as px
import pandas as pd
import plotly.graph_objects as go
import hashlib
from datetime import datetime

# =====================================
# 1. STREAMLIT CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)

# =====================================
# 2. SESSION STATE
# =====================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# =====================================
# 3. DEVICE AND CLASS LABELS
# =====================================

device = torch.device("cpu")

classes = ['Closed', 'Open', 'no_yawn', 'yawn']

# =====================================
# 4. LOAD TRAINED MOBILENETV2 MODEL
# =====================================

@st.cache_resource
def load_model():

    cnn_model = models.mobilenet_v2(weights=None)

    in_features = cnn_model.classifier[1].in_features

    cnn_model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 4)
    )

    model_path = (
        r"C:\Users\mnvij\Downloads"
        r"\driver_drowsiness_model.pth"
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    cnn_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    cnn_model.eval()

    return cnn_model


cnn_model = load_model()

# =====================================
# 5. IMAGE PREPROCESSING
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# 6. SIDEBAR
# =====================================

st.sidebar.title("🚗 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Prediction Analysis",
        "About Project"
    ]
)

# =====================================
# 7. MAIN HEADER
# =====================================

st.title("🚗 Driver Drowsiness Detection")

st.markdown(
    "### AI-Powered Driver Fatigue Monitoring System"
)

st.divider()

# =====================================
# 8. DASHBOARD PAGE
# =====================================

if page == "Dashboard":

    st.subheader("Upload Driver Image")

    uploaded_file = st.file_uploader(
        "Choose a driver image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Driver Image",
            width=400
        )

        input_tensor = transform(image).unsqueeze(0)

        # =====================================
        # 9. MODEL PREDICTION
        # =====================================

        with torch.no_grad():

            output = cnn_model(input_tensor)

            probabilities = torch.softmax(output, dim=1)

            confidence, predicted = torch.max(
                probabilities, 1
            )

        prediction = classes[predicted.item()]

        confidence_score = confidence.item()

        # =====================================
        # 10. FATIGUE CLASSIFICATION
        # =====================================

        if prediction == "Open":

            fatigue_level = 0
            driver_status = "Alert"

        elif prediction == "Closed":

            fatigue_level = 2
            driver_status = "Severe Drowsiness"

        elif prediction == "yawn":

            fatigue_level = 1
            driver_status = "Moderate Drowsiness"

        elif prediction == "no_yawn":

            fatigue_level = 0
            driver_status = "Alert"

        # =====================================
        # 11. STORE PREDICTION HISTORY
        # =====================================

        image_hash = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        existing_hashes = [
            item["Image ID"]
            for item in st.session_state.prediction_history
        ]

        if image_hash not in existing_hashes:

            st.session_state.prediction_history.append({

                "Image ID": image_hash,

                "Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

                "Prediction": prediction,

                "Confidence": round(
                    confidence_score * 100, 2
                ),

                "Fatigue Level": fatigue_level,

                "Driver Status": driver_status

            })

        # =====================================
        # 12. DASHBOARD METRICS
        # =====================================

        st.divider()

        st.subheader("Driver Monitoring Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "CNN Prediction",
                prediction
            )

        with col2:

            st.metric(
                "Confidence Score",
                f"{confidence_score * 100:.2f}%"
            )

        with col3:

            st.metric(
                "Fatigue Level",
                f"{fatigue_level} / 2"
            )

        with col4:

            st.metric(
                "Driver Status",
                driver_status
            )

        # =====================================
        # 13. DRIVER STATUS
        # =====================================

        st.subheader("Driver Status")

        if driver_status == "Alert":

            st.success("Driver Status: Alert")

        elif driver_status == "Moderate Drowsiness":

            st.warning(
                "Driver Status: Moderate Drowsiness"
            )

        else:

            st.error(
                "Driver Status: Severe Drowsiness"
            )

        # =====================================
        # 14. PREDICTION PROBABILITY CHART
        # =====================================

        st.divider()

        st.subheader(
            "CNN Prediction Probability Analysis"
        )

        probability_values = (
            probabilities[0].cpu().numpy()
        )

        probability_df = pd.DataFrame({

            "Class": classes,

            "Probability": probability_values * 100

        })

        fig = px.bar(
            probability_df,
            x="Class",
            y="Probability",
            color="Class",
            text_auto=".2f",
            title="Prediction Confidence by Class"
        )

        fig.update_layout(
            yaxis_title="Confidence (%)",
            xaxis_title="Prediction Class",
            yaxis_range=[0, 100],
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =====================================
        # 15. FATIGUE SEVERITY GAUGE
        # =====================================

        st.divider()

        st.subheader("Fatigue Severity Monitoring")

        gauge = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=fatigue_level,

                title={"text": "Fatigue Level"},

                gauge={

                    "axis": {
                        "range": [0, 2],
                        "tickvals": [0, 1, 2],
                        "ticktext": [
                            "Alert",
                            "Moderate",
                            "Severe"
                        ]
                    },

                    "steps": [

                        {
                            "range": [0, 0.5],
                            "color": "#16A34A"
                        },

                        {
                            "range": [0.5, 1.5],
                            "color": "#FACC15"
                        },

                        {
                            "range": [1.5, 2],
                            "color": "#DC2626"
                        }

                    ],

                    "bar": {"color": "#2563EB"}

                }

            )

        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

    else:

        st.info(
            "Please upload a driver image to begin analysis."
        )

# =====================================
# 16. PREDICTION ANALYSIS PAGE
# =====================================

elif page == "Prediction Analysis":

    st.header("Prediction Analysis")

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    if not history_df.empty:

        st.subheader("Prediction History")

        st.dataframe(
            history_df.drop(
                columns=["Image ID"]
            ),
            use_container_width=True
        )

        # Fatigue distribution
        st.subheader("Fatigue Level Distribution")

        fatigue_chart = px.histogram(
            history_df,
            x="Fatigue Level",
            title="Distribution of Fatigue Predictions",
            nbins=3
        )

        st.plotly_chart(
            fatigue_chart,
            use_container_width=True
        )

        # Clear history
        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Upload images in the Dashboard first."
        )

# =====================================
# 17. ABOUT PROJECT PAGE
# =====================================

elif page == "About Project":

    st.header("About the Project")

    st.write(
        """
        Driver Drowsiness Detection is an AI-based
        computer vision project designed to classify
        driver images into four categories.
        """
    )

    st.subheader("Deep Learning Model")

    st.write("Architecture: MobileNetV2")

    st.write(
        "Classification: Closed, Open, no_yawn, yawn"
    )

    st.subheader("Technologies Used")

    st.write(
        """
        - Python
        - PyTorch
        - MobileNetV2
        - Streamlit
        - Plotly
        - Pandas
        - Computer Vision
        """
    )

    st.info(
        "This is a prototype using uploaded images. "
        "It is not a validated real-time driver safety system."
    )
