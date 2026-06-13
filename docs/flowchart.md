# 📊 Project Flowchart: Malaria Detection AI

## 1. Data Pipeline
```text
[Dataset: Cell Images] 
       |
       v
[Preprocessing: Resize 128x128 & Normalize]
       |
       v
[Data Augmentation: Rotate/Zoom/Flip]
       |
       v
[Split: 80% Train / 20% Validation]
```

## 2. Model Training
```text
[CNN Architecture]
       |-- Conv2D (32) + MaxPool
       |-- Conv2D (64) + MaxPool
       |-- Conv2D (128) + MaxPool
       |-- Flatten + Dropout
       |-- Dense (Sigmoid Output)
       v
[Training: 10 Epochs + Adam Optimizer]
       v
[Save: malaria_model.h5]
```

## 3. Web App Workflow
```text
[User Uploads Cell Image]
       |
       v
[Preprocess Image (128x128)]
       |
       v
[Load Model & Predict]
       |--------------------|
       v                    v
[Label: Infected/Healthy] [Confidence: XX%]
       |                    |
       v                    v
[Grad-CAM Analysis]      [Styled Result Card]
       |
       v
[Final Display on Dashboard]
```
