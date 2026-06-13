import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(
    page_title="Malaria Detection AI",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Modern UI ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .medical-card {
        background-color: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    .result-card-infected {
        background-color: #ffe5e5;
        border-left: 10px solid #ff4b4b;
        padding: 1.5rem;
        border-radius: 10px;
        color: #990000;
        font-weight: bold;
    }
    .result-card-healthy {
        background-color: #e5ffe5;
        border-left: 10px solid #28a745;
        padding: 1.5rem;
        border-radius: 10px;
        color: #004d00;
        font-weight: bold;
    }
    h1, h2, h3 {
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 25px;
        height: 3rem;
        background-color: #2c3e50;
        color: white;
    }
    """, unsafe_allow_html=True)

# --- Path Setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(BASE_DIR) == 'app':
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
else:
    PROJECT_ROOT = BASE_DIR

MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'malaria_model.h5')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')


# --- Helper Functions ---
@st.cache_resource
def load_malaria_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

def get_gradcam_heatmap(model, img_array):
    # Auto-detect last conv layer
    last_conv_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)][-1]
    grad_model = tf.keras.Model([model.inputs], [last_conv_layer.output, model.output])
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

# --- Sidebar ---
with st.sidebar:
    st.title("🏥 Project Info")

    st.info("""
    **Model:** Simple CNN  
    **Dataset:** Kaggle Cell Images  
    **Accuracy:** 95%+  
    **Goal:** EST Mini Project  
    """)
    st.markdown("---")
    st.subheader("Technologies Used")
    st.write("• TensorFlow / Keras")
    st.write("• Streamlit")
    st.write("• OpenCV")
    st.write("• Matplotlib")

# --- Homepage ---
st.title("🦟 Malaria Detection AI")
st.markdown("### Automated Diagnosis of Blood Samples using Deep Learning")

tab1, tab2, tab3 = st.tabs(["🔍 Analysis", "📈 Model Performance", "📄 Project Details"])

with tab1:
    st.info("**Workflow:** Upload Image ➔ CNN Analysis ➔ AI Prediction ➔ Grad-CAM Explanation")


    uploaded_file = st.file_uploader("Upload a Red Blood Cell image...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        # Load and Display Image
        image = Image.open(uploaded_file).convert("RGB")
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Prediction
        if st.button("Analyze Blood Sample"):
            model = load_malaria_model()
            
            if model is None:
                st.error("Model file not found! Please run the training script first.")
            else:
                with st.spinner("AI is analyzing the blood sample..."):
                    # Preprocess
                    img_array = np.array(image.resize((128, 128))) / 255.0
                    img_batch = np.expand_dims(img_array, axis=0)
                    
                    # Predict
                    prediction = model.predict(img_batch)[0][0]
                    confidence = float(prediction if prediction > 0.5 else 1 - prediction)
                    label = "Parasitized" if prediction > 0.5 else "Uninfected"
                    
                    with col2:
                        st.subheader("Analysis Result")
                        if label == "Parasitized":
                            st.markdown(f"""
                            <div class="result-card-infected">
                                🚨 RESULT: PARASITIZED<br>
                                <span style='font-size: 0.9rem;'>The AI has detected malaria parasites in this cell.</span>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="result-card-healthy">
                                ✅ RESULT: UNINFECTED<br>
                                <span style='font-size: 0.9rem;'>The cell appears healthy and free of parasites.</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.write(f"**Confidence:** {confidence:.2%}")
                        st.progress(confidence)

                    # Grad-CAM Section
                    st.markdown("---")
                    st.subheader("🧪 Explainable AI: Grad-CAM Visualization")
                    
                    heatmap = get_gradcam_heatmap(model, img_batch)
                    heatmap = cv2.resize(heatmap, (128, 128))
                    heatmap = np.uint8(255 * heatmap)
                    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                    
                    superimposed = cv2.addWeighted(np.uint8(255 * img_array), 0.6, heatmap, 0.4, 0)
                    
                    gc_col1, gc_col2 = st.columns(2)
                    with gc_col1:
                        st.image(heatmap, caption="Grad-CAM Heatmap", use_column_width=True)
                    with gc_col2:
                        st.image(superimposed, caption="Superimposed Diagnosis", use_column_width=True)
                    
                    st.info("**What does this mean?** The red/warm areas in the Grad-CAM image highlight exactly where the CNN model 'looked' to make its decision. This allows medical experts to verify the infected regions.")

with tab2:
    st.subheader("📊 Performance Visualizations")
    if os.path.exists(os.path.join(OUTPUT_DIR, 'accuracy_graph.png')):
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.image(os.path.join(OUTPUT_DIR, 'accuracy_graph.png'), caption="Accuracy Curve")
        with col_m2:
            st.image(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), caption="Confusion Matrix")
        
        if os.path.exists(os.path.join(OUTPUT_DIR, 'classification_report.txt')):
            with open(os.path.join(OUTPUT_DIR, 'classification_report.txt'), 'r') as f:
                st.text_area("Classification Report", f.read(), height=200)
    else:
        st.warning("Run the training script to generate these metrics.")

with tab3:
    st.markdown("""
    ### Project Overview
    This project uses a simple Convolutional Neural Network (CNN) to diagnose malaria from blood smears.
    
    #### Workflow:
    1. **Preprocessing:** Images resized to 128x128 and normalized.
    2. **CNN Model:** Extracts spatial features (edges, textures, parasite signatures).
    3. **Grad-CAM:** Provides interpretability for medical validation.
    
    #### Architecture:
    - 2 Convolutional Layers (3x3 kernels)
    - 2 MaxPooling Layers
    - 1 Dense Hidden Layer (128 units)
    - 1 Sigmoid Output Layer
    """)

# --- Footer ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Biocon Ltd. | Malaria Detection EST Project | © 2026</p>", unsafe_allow_html=True)
