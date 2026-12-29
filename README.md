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

- [About The Project](#about-the-project)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Dataset Description](#dataset-description)
- [Learning Methods](#learning-methods)
- [System Workflow & Preprocessing](#system-workflow--preprocessing)
- [Model Evaluation & Results](#model-evaluation--results)
- [Application Architecture & Core Functions](#application-architecture--core-functions)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Local Usage](#installation--local-usage)
- [Deployment Notes (Streamlit Cloud)](#deployment-notes-streamlit-cloud)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## 📖 About The Project

**Study Smarter (Predicting How Students Learn Best)** is a Machine Learning and Deep Learning project that uses an **Artificial Neural Network (ANN)** regression model built with TensorFlow and Keras to estimate students' academic marks based on their study habits, academic background, and chosen learning method.

Deployed as an interactive **Streamlit** web application, it translates model predictions into practical guidance by comparing five study methods side by side, simulating realistic habit improvements, generating a personalized 7-day study schedule, and tracking student progress over time.

---

## 🎯 Project Objectives

- Analyze the relationship between students' study habits and academic performance.
- Compare predicted marks across five distinct learning methods for the same student profile.
- Build and train an Artificial Neural Network regression model using TensorFlow/Keras.
- Evaluate model accuracy on unseen data using standard regression metrics (**MAE**, **RMSE**, **R²**).
- Visualize actual vs. predicted marks and individual student progress over time.
- Deliver personalized, actionable study plans through an accessible web interface.

---

## ✨ Key Features

| Feature | Description |
|:---|:---|
| 🧠 **Multi-Method Prediction** | Estimates expected marks for 5 study methods using a trained Keras neural network with animated scoring cards and progress bars. |
| 📈 **What-If Habit Tips** | Simulates single-habit improvements (sleep, distraction, study hours, attendance, GPA) and displays changes that boost predicted marks by **+0.5 marks or more**. |
| 🗓️ **Personalized 7-Day Plan** | Generates a weekly study schedule (6 study days + 1 rest day) alternating between the top two recommended methods and sizing sessions by distraction level. |
| ⏱️ **Exam Countdown Advisor** | Tracks days remaining until the exam and adjusts advice for final week, mid-stage, or early preparation. |
| ✅ **Saved Study History** | Logs every recommendation with its timestamp, habits, best/worst method, and marks in `history.csv` and charts progress over time. |
| 👥 **Student Profiles** | Keeps each student's history and progress chart separated by name. |
| 👩‍🏫 **Teacher View (Admin Only)** | Password-protected dashboard (`st.secrets`) showing class average best mark, latest result per student, and most recommended methods. |
| 🕒 **Live Timezone Clock** | Embedded JavaScript clock supporting multiple time zones (default: `Asia/Amman`). |

---

## 📊 Dataset Description

The project uses a **synthetic dataset** (`students.csv`) generated with NumPy, containing **3,000 simulated student records**.

### Overview

| Property | Value |
|:---|:---|
| **Dataset Type** | Synthetic Dataset |
| **Number of Records** | 3,000 |
| **Input Features** | 6 (5 numerical + 1 categorical) |
| **Target Variable** | `marks` (`0 – 100`) |
| **Problem Type** | Regression |
| **Train / Test Split** | 80% Training / 20% Testing (`random_state=42`) |

### Features

| Feature | Type | App Input Range | Description |
|:---|:---|:---|:---|
| `study_hours` | Numerical | `2 – 30` | Weekly hours spent studying |
| `sleep_hours` | Numerical | `4.0 – 10.0` | Average hours of sleep per night |
| `attendance` | Numerical | `50 – 100` | Class attendance percentage (%) |
| `prev_gpa` | Numerical | `1.5 – 4.0` | Previous academic GPA |
| `distraction` | Numerical | `0 – 10` | Self-reported distraction level (`0` = none, `10` = very high) |
| `method` | Categorical | 5 methods | Learning method used by the student |
| `marks` | **Target** | `0 – 100` | Student's academic mark |

---

## 📚 Learning Methods

The model evaluates and compares five study methods:

| Method Key | Display Name | Recommended Approach |
|:---|:---|:---|
| `practice_tests` | Practice Tests | Test yourself frequently from memory, then review mistakes with short quizzes. |
| `flashcards` | Flashcards | Review short sets of key terms and formulas daily (15–20 minutes beats cramming). |
| `group_study` | Group Study | Study with classmates using a clear agenda, no phones, and mutual explanations. |
| `reading_notes` | Reading Notes | Rewrite notes into summaries in your own words and verify against the source. |
| `video_lectures` | Video Lectures | Pause videos often and attempt problems before watching the solution. |

---

## ⚙️ System Workflow & Preprocessing

1. **User Input:** The student enters their name, five habit metrics, and exam date in the Streamlit UI.
2. **Feature Scaling:** The 5 numerical features (`study_hours`, `sleep_hours`, `attendance`, `prev_gpa`, `distraction`) are scaled with the saved `scaler.pkl`.
3. **One-Hot Encoding:** The categorical `method` column is encoded into 5 binary columns aligned to `METHODS`.
4. **Tensor Assembly:** Scaled numerical values and one-hot vectors are stacked into a `float32` array.
5. **Neural Network Inference:** `study_predictor.keras` predicts marks for all 5 methods simultaneously; outputs are clipped to `[0, 100]`.
6. **Simulation & Planning:** The app runs habit-improvement scenarios, assigns a performance level (`Excellent` ≥ 80, `Good` ≥ 65, `Needs work` < 65), produces exam-stage advice, and builds a 7-day study plan.
7. **Logging & Visualization:** Results are appended to `history.csv`, shown as animated cards and charts, and aggregated in the admin-only Teacher View.

---

## 🏆 Model Evaluation & Results

Evaluated on the **20% held-out test set** (`random_state=42`) that the model did not train on:

| Metric | Value | Interpretation |
|:---|:---:|:---|
| **MAE** | `3.32` | Average absolute error in predicted marks |
| **RMSE** | *Dynamic in app* | Typical error magnitude (computed live from `students.csv`) |
| **R² Score** | `0.835` | ~83.5% of mark variation explained by the model |

Inside the app, the **Model performance** section renders **MAE**, **RMSE**, **R²**, and an interactive **Actual vs. Predicted** scatter plot whenever `students.csv` is present.

---

## 🧩 Application Architecture & Core Functions

| Module / Area | Core Functions | Responsibility |
|:---|:---|:---|
| **ML & Prediction Core** | `load_files()`, `preprocess()`, `predict_methods()`, `get_model_metrics()` | Cached model/scaler loading, preprocessing, inference across 5 methods, and test-set evaluation. |
| **Recommendations & Planning** | `build_scenarios()`, `predictive_tips()`, `performance_level()`, `exam_advice()`, `build_weekly_plan()` | What-if simulations, performance banding, exam countdown advice, and 7-day schedule generation. |
| **Data Storage (CSV History)** | `save_history()`, `load_history()`, `delete_student_history()` | Appending, reading, and deleting student recommendation logs in `history.csv`. |
| **UI, Navigation & Pages** | `render_lobby()`, `go_to_app()`, `render_cards()`, `render_teacher_view()`, `render_sidebar_features()`, `render_sidebar_profiles()` | Lobby landing page, animated prediction cards, sidebar menus, and admin Teacher View dashboard. |
| **Utilities & Auth** | `admin_login()`, `now_str()`, `today_local()`, `clock_widget()`, `set_background()` | Secure password login (`hmac.compare_digest` + `st.secrets`), timezone handling, live JS clock, and Base64 background styling. |

---

## 🛠️ Tech Stack

- **Language:** Python 3.11 / 3.12
- **Deep Learning:** TensorFlow / Keras
- **Machine Learning & Evaluation:** Scikit-learn, Joblib
- **Data Processing:** Pandas, NumPy
- **Web Interface:** Streamlit, Custom HTML/CSS, JavaScript (embedded clock widget)
- **Deployment:** Streamlit Community Cloud

---

## 📂 Project Structure

```text
redicts-how-students-learn-best/
├── app.py                   # Main Streamlit web application
├── train.py                 # Model training script
├── evaluate.py              # Offline model evaluation script
├── study_predictor.keras    # Trained Keras neural network model
├── scaler.pkl               # Saved feature scaler (joblib)
├── students.csv             # Synthetic dataset (3,000 records)
├── history.csv              # Saved recommendation history (auto-created)
├── background.jpg           # Study app background image
├── lobby_bg.jpg             # Landing/lobby background image
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
