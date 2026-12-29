<div align="center">

# 🎓 Study Smarter — Predicting How Students Learn Best

**An end-to-end Deep Learning & Streamlit web application that predicts student academic marks across five study methods and builds personalized, data-driven study plans.**

[![Live Demo](https://img.shields.io/badge/Live_App-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://smarter-test.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras_ANN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Preprocessing-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Deployed-success?style=for-the-badge)]()

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Model Performance](#-model-performance)
- [Dataset Description](#-dataset-description)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [System Workflow & Preprocessing](#-system-workflow--preprocessing)
- [Installation & Local Usage](#-installation--local-usage)
- [Limitations & Future Work](#-limitations--future-work)
- [Author](#-author)

---

## 📖 Overview

**Study Smarter** combines an **Artificial Neural Network (ANN)** regression model with an interactive **Streamlit** dashboard. Instead of giving generic study advice, the app evaluates a student's habits (study hours, sleep, attendance, previous GPA, and distraction level) across **five different study methods**, predicts the expected mark for each, and recommends the method most likely to maximize performance.

It also runs **"what-if" habit simulations** to show exactly how much a student's predicted mark can improve by sleeping closer to 8 hours, reducing distractions, or adding study hours.

---

## ✨ Key Features

| Feature | Description |
|:---|:---|
| 🧠 **Multi-Method Prediction** | Compares `practice_tests`, `flashcards`, `group_study`, `reading_notes`, and `video_lectures` in real time using animated scoring cards. |
| 📈 **What-If Habit Tips** | Simulates single-habit improvements and highlights changes that boost predicted marks by **+0.5 marks or more**. |
| 🗓️ **Personalized 7-Day Plan** | Generates a weekly study schedule (6 study days + 1 rest day) with session durations adapted to distraction level and sleep. |
| ⏱️ **Exam Countdown Advisor** | Adjusts study strategy automatically depending on whether the exam is in the final week, mid-stage, or early stage. |
| ✅ **Progress Tracking** | Logs every recommendation with a timestamp into `history.csv` and visualizes student progress over time. |
| 👩‍🏫 **Admin / Teacher View** | Password-protected dashboard (`st.secrets`) displaying class averages, latest results per student, and most recommended methods. |

---

## 🏆 Model Performance

Evaluated on a **20% held-out test set** (`random_state=42`) that the neural network did not see during training:

| Metric | Value | Meaning |
|:---|:---:|:---|
| **MAE** | `3.32` | Average prediction error in marks |
| **R² Score** | `0.835` | ~83.5% of mark variation explained by the model |

> *Note: Performance metrics are also rendered dynamically inside the app alongside an Actual vs. Predicted scatter plot when `students.csv` is present.*

---

## 📊 Dataset Description

The model is trained on a **synthetic dataset** (`students.csv`) of **3,000 simulated student records** generated with NumPy.

| Feature | Type | Range / Values | Description |
|:---|:---|:---|:---|
| `study_hours` | Numerical | `2 – 30` | Weekly hours spent studying |
| `sleep_hours` | Numerical | `4.0 – 10.0` | Average nightly sleep hours |
| `attendance` | Numerical | `50 – 100` | Class attendance percentage (%) |
| `prev_gpa` | Numerical | `1.5 – 4.0` | Previous academic GPA |
| `distraction` | Numerical | `0 – 10` | Self-reported distraction level |
| `method` | Categorical | 5 methods | Learning method used by the student |
| `marks` | **Target** | `0 – 100` | Predicted academic mark (Regression) |

---

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow / Keras (`.keras` saved model)
- **Machine Learning & Metrics:** Scikit-learn (`train_test_split`, scaler via `joblib`, MAE, RMSE, R²)
- **Data Processing:** Pandas, NumPy
- **Frontend & Deployment:** Streamlit, Custom HTML/CSS, JavaScript (live timezone clock), Streamlit Community Cloud

---

## 📂 Project Structure

```text
redicts-how-students-learn-best/
├── app.py                   # Main Streamlit application & UI
├── train.py                 # Model training script
├── evaluate.py              # Offline model evaluation script
├── study_predictor.keras    # Trained Keras neural network model
├── scaler.pkl               # Saved feature scaler (joblib)
├── students.csv             # Synthetic dataset (3,000 records)
├── history.csv              # Saved recommendation logs (auto-created)
├── background.jpg           # Main app background image
├── lobby_bg.jpg             # Landing / lobby background image
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
