# 📽️ PPT Content: Malaria Detection Presentation

### Slide 1: Title Slide
- **Project Title**: Malaria Detection Using CNN
- **Objective**: Automated diagnosis of blood samples
- **Presented By**: [Your Name]
- **Organization**: Biocon Ltd. / College Mini Project

### Slide 2: Introduction
- Malaria is a deadly disease caused by parasites.
- Diagnosis usually requires high-end microscopes and experts.
- AI can assist doctors by providing instant, accurate screening.

### Slide 3: Problem Statement
- Manual diagnosis is slow and prone to human error.
- Shortage of pathologists in malaria-prone regions.
- Need for a lightweight, automated diagnostic tool.

### Slide 4: Methodology (Workflow)
- Data Collection (Kaggle Dataset)
- Preprocessing (Resizing, Normalization)
- Training (Simple CNN Architecture)
- Evaluation (Accuracy, F1-Score)
- Explainability (Grad-CAM)

### Slide 5: CNN Architecture
- **Layer 1**: 32 filters, 3x3 Conv + MaxPool
- **Layer 2**: 64 filters, 3x3 Conv + MaxPool
- **Layer 3**: 128 filters, 3x3 Conv + MaxPool
- **Classifier**: Flatten + Dense (128) + Dropout + Sigmoid

### Slide 6: Results & Evaluation
- **Accuracy**: ~95%
- **F1-Score**: High balance between Precision and Recall
- **Confusion Matrix**: Shows minimal False Positives/Negatives.

### Slide 7: Grad-CAM Explainability
- Shows "where the AI is looking".
- Crucial for medical validation.
- Builds trust between doctors and AI systems.

### Slide 8: Web Application
- Built using **Streamlit**.
- Upload red blood cell image.
- Get instant prediction + Confidence level.
- Visual Grad-CAM output for transparency.

### Slide 9: Conclusion & Future Work
- Successfully built a diagnostic tool with 95%+ accuracy.
- Deployment-ready for Streamlit Cloud/Hugging Face.
- Future: Multi-class classification for different parasite species.

### Slide 10: Thank You
- Questions?
