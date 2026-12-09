# Tomato Plant Disease Detection

An end-to-end deep learning web application built with **TensorFlow/Keras**, **Streamlit**, and **Docker** to classify tomato leaf conditions from uploaded images.

## What Makes This Project Solid

- **Cached Inference Pipeline:** Uses `@st.cache_resource` so the Keras model loads once per worker process instead of on every interaction.
- **Input & Shape Validation:** Verifies uploaded images with Pillow, normalizes inputs (`224x224` RGB scaled to `[0, 1]`), checks that model output dimensions match `CLASS_NAMES`, and flags low-confidence predictions.
- **Containerized Deployment:** Uses a slim Python image running as a non-root `appuser` with a container `HEALTHCHECK` and `.dockerignore` rules.

## Project Structure

```text
tomato-disease-detection/
|
├── app.py                 # Streamlit application
├── Dockerfile             # Docker deployment
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── tomato_model.h5        # Trained CNN model
├── src/                   # Training scripts and preprocessing
│   ├── train.py
│   ├── model.py
│   └── preprocess.py
├── screenshots/           # Screenshots for README & PPT
└── docs/                  # Additional documentation (optional)

---

## 📊 Dataset

- **Source:** Kaggle – Tomato Plant Disease Dataset
- **Total Classes:** 11 (healthy + diseased)
- **Dataset is not included due to size constraints**

**Classes:**
Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot,
Spider_mites Two-spotted_spider_mite, Target_Spot, Tomato_Yellow_Leaf_Curl_Virus,
Tomato_mosaic_virus, healthy, powdery_mildew

---

## 🧠 Model Details

- **Model Type:** Convolutional Neural Network (CNN)
- **Framework:** TensorFlow / Keras
- **Image Size:** 224 × 224
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Epochs:** 10
- **Batch Size:** 32
- **Validation Accuracy:** ~78–82%

---

## 📈 Epoch-wise Training Summary

| Epoch | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
|-------|-------------------|--------------------|---------------|-----------------|
| 1     | 42%               | 49%                | 1.61          | 1.52            |
| 2     | 60%               | 66%                | 1.10          | 0.94            |
| 3     | 65%               | 74%                | 0.97          | 0.75            |
| 4     | 69%               | 71%                | 0.87          | 0.93            |
| 5     | 71%               | 76%                | 0.81          | 0.67            |
| 6     | 73%               | 75%                | 0.76          | 0.84            |
| 7     | 73%               | 77%                | 0.74          | 0.71            |
| 8     | 75%               | 78%                | 0.68          | -               |
| 9     | 76%               | 79%                | -             | -               |
| 10    | 77–80%            | 78–80%             | -             | -               |

**Observations:**
- Steady increase in accuracy shows effective learning.
- Validation accuracy closely tracks training accuracy → good generalization.
- Minor fluctuations in validation loss are expected due to dataset diversity.
- CPU-only training caused longer epoch durations (~30–40 min per epoch).

**Limitations:**
- Accuracy can improve with transfer learning (MobileNetV2, ResNet50) and GPU acceleration.
- Model is trained on a fixed dataset and may need retraining for real-world scenarios.

---

## 🖼️ Screenshots

- Model Training
- Streamlit Interface
- Prediction Result

---

## 🚀 How to Run

### Setup (Without Docker)

```bash
git clone [https://github.com/DudalaShrujana/tomato-disease-detection.git](https://github.com/DudalaShrujana/tomato-disease-detection.git)
cd tomato-disease-detection
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.)*

## How to Run with Docker

```bash
docker build -t tomato-disease-app .
docker run -d --name tomato-disease -p 8501:8501 tomato-disease-app
```

Open `http://localhost:8501` in your browser.

## Honest Engineering Notes & Next Steps

- **Dataset & Generalization:** Field images with lighting shifts, occlusion, or complex backgrounds can behave differently from controlled dataset images; adding transfer learning (such as MobileNetV2) and a held-out test confusion matrix are strong next improvements.
- **Model Artifact Management:** Large `.h5` weights are best tracked via Git LFS or release artifacts rather than standard Git history.

## Author

**Dudala Shrujana**  
GitHub: [https://github.com/DudalaShrujana](https://github.com/DudalaShrujana)