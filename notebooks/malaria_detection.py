# ============================================================
# MALARIA DETECTION USING CNN - Complete Training Pipeline
# Biocon Ltd. | College Mini Project (EST Submission)
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# %% --- Step 1: Set Paths & Constants ---
try:
    # Works when running as a .py script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(BASE_DIR) == 'notebooks':
        PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
    else:
        PROJECT_ROOT = BASE_DIR
except NameError:
    # Fallback for Jupyter Notebook / Google Colab
    PROJECT_ROOT = os.getcwd()
    if os.path.basename(PROJECT_ROOT) == 'notebooks':
        PROJECT_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, '..'))

DATASET_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'cell_images')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10

# Dataset Validation
if not os.path.exists(DATASET_DIR):
    print(f"❌ Error: Dataset directory not found at {DATASET_DIR}")
    print("Please ensure the 'dataset/cell_images' folder exists in the project root.")
    import sys
    sys.exit(1)

# %% --- Step 2: Class Distribution Visualization ---
print("\n--- Analyzing Dataset ---")
categories = ['Parasitized', 'Uninfected']
counts = [len(os.listdir(os.path.join(DATASET_DIR, cat))) for cat in categories]

plt.figure(figsize=(8, 5))
sns.barplot(x=categories, y=counts, palette='viridis')
plt.title('Dataset Class Distribution', fontsize=14, fontweight='bold')
plt.ylabel('Number of Images')
plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
plt.close()

# %% --- Step 3: Data Generators (Preprocessing & Augmentation) ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='binary', subset='training', 
    seed=42, classes=['Parasitized', 'Uninfected']
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='binary', subset='validation', 
    shuffle=False, classes=['Parasitized', 'Uninfected']
)


# Save Preprocessing/Augmentation Sample
sample_batch = next(train_generator)
plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(sample_batch[0][i])
    plt.title("Augmented Sample")
    plt.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sample_images.png'))
plt.close()

# Preprocessing visualization (Original vs Normalized)
img_path = os.path.join(DATASET_DIR, 'Parasitized', os.listdir(os.path.join(DATASET_DIR, 'Parasitized'))[0])
original = cv2.imread(img_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
resized = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
normalized = resized / 255.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
ax1.imshow(resized); ax1.set_title("Resized (128x128)")
ax2.imshow(normalized); ax2.set_title("Normalized (0-1 Range)")
plt.savefig(os.path.join(OUTPUT_DIR, 'preprocessing.png'))
plt.close()

# %% --- Step 4: Build CNN Model ---
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

BATCH_SIZE = 16
EPOCHS = 10

# ... (rest of the validation code) ...

# Compile with a lower learning rate for stability
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# %% --- Step 5: Training ---
callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
    ModelCheckpoint(os.path.join(MODEL_DIR, 'best_malaria_model.keras'), save_best_only=True)
]

print("\n--- Training Started ---")
history = model.fit(train_generator, epochs=EPOCHS, validation_data=val_generator, callbacks=callbacks)

# %% --- Step 6: Generate Accuracy & Loss Graphs ---
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy'); plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_graph.png'))
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss'); plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, 'loss_graph.png'))
plt.close()

# %% --- Step 7: Confusion Matrix & Report ---
val_generator.reset()
y_pred_prob = model.predict(val_generator)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
y_true = val_generator.classes

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Healthy', 'Infected'], yticklabels=['Healthy', 'Infected'])
plt.title('Confusion Matrix')
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.close()

report = classification_report(y_true, y_pred, target_names=['Healthy', 'Infected'])
with open(os.path.join(OUTPUT_DIR, 'classification_report.txt'), 'w') as f:
    f.write(report)

# %% --- Step 8: Save Final Model ---
model.save(os.path.join(MODEL_DIR, 'malaria_model.h5'))
print("\n✅ Model saved as: models/malaria_model.h5")

# %% --- Step 9: Simple Grad-CAM for outputs/ ---
def get_gradcam(model, img_array):
    last_conv_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)][-1]
    grad_model = tf.keras.Model([model.inputs], [last_conv_layer.output, model.output])
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Test on one infected cell
sample_img, _ = val_generator.next()
img = sample_batch[0][0]
heatmap = get_gradcam(model, np.expand_dims(img, axis=0))
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
superimposed = cv2.addWeighted(np.uint8(255 * img), 0.6, heatmap, 0.4, 0)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.imshow(img); plt.title("Original Cell")
plt.subplot(1, 2, 2); plt.imshow(superimposed); plt.title("Grad-CAM Result")
plt.savefig(os.path.join(OUTPUT_DIR, 'gradcam_output.png'))
plt.close()

print("\n🎉 ALL OUTPUTS GENERATED SUCCESSFULLY IN 'outputs/' FOLDER")
