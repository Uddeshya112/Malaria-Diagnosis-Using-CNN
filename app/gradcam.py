# ============================================================
# GRAD-CAM VISUALIZATION MODULE
# Highlights infected regions in cell images for explainability
# ============================================================

import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model


def get_gradcam_heatmap(model, img_array, last_conv_layer_name=None):
    """
    Generate Grad-CAM heatmap for a given image.
    
    Args:
        model: Trained Keras model
        img_array: Preprocessed image array (1, 128, 128, 3)
        last_conv_layer_name: Name of the last conv layer (auto-detected if None)
    
    Returns:
        heatmap: Grad-CAM heatmap as numpy array
    """
    # Auto-detect last conv layer if not specified
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    # Create a model that outputs both the conv layer output and the prediction
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Compute gradient of the predicted class with respect to conv layer output
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        predicted_class = predictions[0][0]

    # Get gradients
    grads = tape.gradient(predicted_class, conv_outputs)

    # Pool the gradients over all axes except the channel axis
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel by its corresponding gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize heatmap to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(original_img, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.
    
    Args:
        original_img: Original image (128, 128, 3) in [0, 1] range
        heatmap: Grad-CAM heatmap
        alpha: Transparency of the overlay
    
    Returns:
        superimposed_img: Image with Grad-CAM overlay
    """
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))

    # Convert heatmap to RGB using colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Superimpose on original image
    img_uint8 = np.uint8(255 * original_img)
    superimposed = cv2.addWeighted(img_uint8, 1 - alpha, heatmap_colored, alpha, 0)

    return superimposed


def visualize_gradcam(model, image_path, img_size=128, save_path=None):
    """
    Complete Grad-CAM visualization for a single image.
    
    Args:
        model: Trained Keras model
        image_path: Path to the cell image
        img_size: Image size (default 128)
        save_path: Optional path to save the figure
    """
    # Load and preprocess image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (img_size, img_size))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)

    # Get prediction
    prediction = model.predict(img_batch, verbose=0)[0][0]
    label = "Parasitized" if prediction > 0.5 else "Uninfected"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    # Generate Grad-CAM heatmap
    heatmap = get_gradcam_heatmap(model, img_batch)

    # Overlay heatmap on image
    superimposed = overlay_gradcam(img_normalized, heatmap)

    # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_normalized)
    axes[0].set_title("Original Image", fontsize=13, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title("Grad-CAM Heatmap", fontsize=13, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(superimposed)
    color = 'red' if label == "Parasitized" else 'green'
    axes[2].set_title(f"Prediction: {label} ({confidence:.1%})",
                      fontsize=13, fontweight='bold', color=color)
    axes[2].axis('off')

    plt.suptitle("Grad-CAM Explainability Visualization",
                 fontsize=15, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()


# ============================================================
# MAIN: Run Grad-CAM on sample images
# ============================================================
if __name__ == "__main__":
    import os

    # Compute absolute paths from this script's location
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'malaria_cnn_model.keras')
    DATASET_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'cell_images')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load trained model
    print("Loading model...")
    model = load_model(MODEL_PATH)
    print("Model loaded!")

    # Test on a Parasitized image
    para_dir = os.path.join(DATASET_DIR, "Parasitized")
    para_files = [f for f in os.listdir(para_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    para_img = os.path.join(para_dir, para_files[0])
    print(f"\nGrad-CAM for Parasitized image: {para_img}")
    visualize_gradcam(model, para_img, save_path=os.path.join(OUTPUT_DIR, "gradcam_parasitized.png"))

    # Test on an Uninfected image
    uninf_dir = os.path.join(DATASET_DIR, "Uninfected")
    uninf_files = [f for f in os.listdir(uninf_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    uninf_img = os.path.join(uninf_dir, uninf_files[0])
    print(f"\nGrad-CAM for Uninfected image: {uninf_img}")
    visualize_gradcam(model, uninf_img, save_path=os.path.join(OUTPUT_DIR, "gradcam_uninfected.png"))

    print("\n✅ Grad-CAM visualizations complete!")
