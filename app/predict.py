# ============================================================
# SINGLE IMAGE PREDICTION SYSTEM
# Test any cell image for malaria detection
# ============================================================

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Add parent dir to path for gradcam import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gradcam import get_gradcam_heatmap, overlay_gradcam

IMG_SIZE = 128
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'malaria_cnn_model.keras')


def predict_image(image_path, model=None, show_gradcam=True):
    """
    Predict whether a cell image is Parasitized or Uninfected.
    
    Args:
        image_path: Path to the cell image
        model: Pre-loaded model (loads from disk if None)
        show_gradcam: Whether to show Grad-CAM visualization
    """
    # Load model if not provided
    if model is None:
        print("Loading model...")
        model = load_model(MODEL_PATH)

    # Load and preprocess image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Error: Could not read image at '{image_path}'")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)

    # Make prediction
    prediction = model.predict(img_batch, verbose=0)[0][0]
    label = "PARASITIZED (Malaria Infected)" if prediction > 0.5 else "UNINFECTED (Healthy)"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    # Print results
    print("\n" + "=" * 50)
    print("  🔬 MALARIA DETECTION RESULT")
    print("=" * 50)
    print(f"  Image:      {os.path.basename(image_path)}")
    print(f"  Prediction: {label}")
    print(f"  Confidence: {confidence:.2%}")
    print("=" * 50)

    if show_gradcam:
        # Generate Grad-CAM
        heatmap = get_gradcam_heatmap(model, img_batch)
        superimposed = overlay_gradcam(img_normalized, heatmap)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(img_normalized)
        axes[0].set_title("Original", fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title("Grad-CAM Heatmap", fontweight='bold')
        axes[1].axis('off')

        color = 'red' if prediction > 0.5 else 'green'
        axes[2].imshow(superimposed)
        axes[2].set_title(f"{label}\nConfidence: {confidence:.2%}",
                          fontweight='bold', color=color, fontsize=10)
        axes[2].axis('off')

        plt.suptitle("Malaria Detection with Grad-CAM", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return {"label": label, "confidence": float(confidence), "raw_score": float(prediction)}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command line usage: python predict.py path/to/image.png
        image_path = sys.argv[1]
    else:
        # Interactive mode
        image_path = input("Enter path to cell image: ").strip().strip('"')

    predict_image(image_path)
