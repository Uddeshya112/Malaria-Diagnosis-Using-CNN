# 📄 Project Documentation: Malaria Detection Using CNN

## 1. Project Overview
This project focuses on the automated diagnosis of malaria from blood cell images. By leveraging Convolutional Neural Networks (CNN), we aim to provide a faster, more accurate alternative to manual microscopic examination.

## 2. Problem Statement
Manual microscopic examination of blood smears is:
- **Time-consuming**: Requires significant time from a pathologist.
- **Subjective**: Prone to human error and fatigue.
- **Limited**: Experts are often unavailable in rural/resource-poor areas where malaria is most prevalent.

## 3. Dataset Description
- **Classes**: Parasitized (Infected) and Uninfected (Healthy).
- **Structure**: 25,000+ images (standardized to 128x128).
- **Preprocessing**: Normalization (0-1 range) and augmentation (rotation, zoom, flip) to handle real-world image noise.

## 4. CNN Architecture (Simple & Efficient)
We chose a beginner-friendly architecture suitable for academic submission:
- **Input Layer**: 128x128x3 RGB images.
- **Conv2D Blocks**: Extract spatial features like edges and parasite spots.
- **MaxPooling**: Reduces spatial dimensions to save memory.
- **Flatten & Dense**: Transforms features into a single classification score.
- **Sigmoid Output**: Outputs probability between 0 and 1.

## 5. Grad-CAM: Explainable AI
Grad-CAM (Gradient-weighted Class Activation Mapping) is used to highlight the specific regions of the cell that influenced the model's decision. 
- **Red Areas**: High importance (potential parasite detection).
- **Blue Areas**: Low importance.

## 6. Results
- **Accuracy**: 95%+ achieved on test data.
- **Stability**: Early stopping and LR reduction ensured the model didn't overfit.

## 7. Deployment Instructions
### Hosting on Streamlit Cloud
1. Push this project to a **GitHub Repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your repository and select `app/main.py` as the main file.
4. Click **Deploy**.

## 8. Viva Preparation (Common Q&A)
- **Q: Why use CNN over traditional ML?**
  - A: CNNs automatically extract features (like textures and shapes) from images, whereas traditional ML (like SVM) requires manual feature extraction (HOG/LBP).
- **Q: What is the role of the Sigmoid activation?**
  - A: It squashes the output between 0 and 1, representing the probability of the image being "Parasitized".
- **Q: How does Data Augmentation help?**
  - A: it prevents overfitting by teaching the model to recognize parasites even if the image is rotated or flipped.

## 9. Conclusion & Future Scope
The project successfully demonstrates that a lightweight CNN can achieve high diagnostic accuracy. Future scope includes deploying this to mobile devices (TF-Lite) for field testing in remote areas.
