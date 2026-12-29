import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import joblib
import time
import base64
import math
import hmac
import os
import sqlite3
import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras

st.set_page_config(page_title="Study Smarter", page_icon="🎓", layout="wide")

TITLE = "🎓 Study Smarter"
SUBTITLE = "Enter your study habits. The model predicts your marks for each study method and recommends the one most likely to work for you."

HISTORY_FILE = "history.csv"
HISTORY_COLS = [
    "timestamp", "student", "study_hours", "sleep_hours", "attendance", "prev_gpa",
    "distraction", "best_method", "best_mark", "worst_method", "worst_mark",
    "exam_date", "days_to_exam",
]
# Serializes reads and writes to the history file and the database within this server process.
_history_lock = threading.Lock()

# Real-result database and retraining settings
DB_FILE = "study_data.db"
MODEL_FILE = "study_predictor.keras"
MIN_NEW_ROWS = 30        # minimum saved real results before retraining is allowed
RETRAIN_EPOCHS = 5

CLOCK_ZONES = {
    "Amman (Jordan)": "Asia/Amman",
    "UTC": "UTC",
    "London": "Europe/London",
    "New York": "America/New_York",
    "Dubai": "Asia/Dubai",
    "Istanbul": "Europe/Istanbul",
}

# Countdowns and default dates use Amman time. The clock widget can show other zones,
# but saved results and day counts always follow Amman.
APP_TZ = "Asia/Amman"

NUM = ["study_hours", "sleep_hours", "attendance", "prev_gpa", "distraction"]
METHODS = ["practice_tests", "flashcards", "group_study", "reading_notes", "video_lectures"]
ACTUAL_COLS = NUM + ["method", "marks"]
MAX_STUDY_HOURS = 168  # 7 days * 24 hours

METHOD_ADVICE = {
    "practice_tests": "Test yourself often. Answer questions from memory, then check your mistakes. Short quizzes every few days work well.",
    "flashcards": "Review short sets of key terms and formulas every day. Fifteen to twenty minutes daily beats one long session.",
    "group_study": "Study with classmates, but agree on a clear agenda and keep phones away. Explaining topics to each other helps most.",
    "reading_notes": "Rewrite your notes as summaries in your own words, then check them against the source. Re-reading alone is weak.",
    "video_lectures": "Pause videos often and try the problems yourself before watching the solution. Watching without practicing rarely raises marks.",
}

ROADMAP_LIVE = [
    ("Method predictions", "Compare five study methods with a trained neural network model."),
    ("Exam countdown", "Days left and advice that changes as the exam gets closer."),
    ("Weekly study plan", "A 7-day schedule built from your study hours and distraction level."),
    ("Saved history", "Every recommendation is stored with its timestamp and shown as a chart."),
    ("Student profiles", "Each student keeps their own history and progress chart."),
    ("Teacher view", "See class-level results at a glance."),
]

ROADMAP_NEXT = [
    ("Study timer", "A built-in Pomodoro timer that logs your study sessions."),
    ("Progress report", "Download your history as a PDF or Excel file."),
    ("Exam reminders", "Get reminded of study milestones as your exam approaches."),
    ("Permanent storage", "Save history to a database so it survives app restarts."),
    ("Mobile layout", "A layout tuned for phones and small screens."),
]

APP_INFO = [
    ("Predicts your marks", "A trained neural network estimates your marks for five study methods."),
    ("Recommends a method", "Shows the study method most likely to work for your habits."),
    ("Shows what to change", "Tests habit changes such as more sleep or less distraction and shows the possible gain."),
    ("Plans your week", "Builds a 7-day study schedule from your study hours and distraction level."),
    ("Counts down to exams", "Shows the days left and adjusts the advice as the exam gets closer."),
    ("Tracks progress", "Saves each recommendation with its timestamp so you can see how your results change."),
    ("Teacher view", "Teachers see class-level results, average marks and the most recommended methods in one place."),
]

HOW_IT_WORKS = [
    "Enter your study habits and exam date.",
    "Click Recommend a study method.",
    "Read your predicted marks, tips and weekly plan.",
    "Come back later and compare your results in Study history.",
    "Teachers can open Teacher view to see the whole class.",
]

LOBBY_BG = "lobby_bg.jpg"
APP_BG = "background.jpg"

LOBBY_ICONS = ["🧠", "📈", "📉", "🗓️", "⏱️", "✅", "👩‍🏫"]

LOBBY_CSS = """
<style>
.block-container { background: rgba(5, 12, 30, 0.3) !important; }
.lobby-title { font-size: 52px; font-weight: 800; color: #ffffff; margin: 0 0 8px 0; text-shadow: 0 2px 12px rgba(0,0,0,0.8); }
.lobby-sub { color: #ffffff; font-size: 19px; line-height: 1.6; margin: 0 0 26px 0; max-width: 900px; text-shadow: 0 1px 6px rgba(0,0,0,0.8); }
.lobby-section { font-size: 30px; font-weight: 700; color: #ffffff; margin: 30px 0 16px 0; text-shadow: 0 2px 8px rgba(0,0,0,0.8); }
.lobby-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-bottom: 12px; }
.lobby-card {
    background: rgba(10, 25, 55, 0.95);
    border: 1.5px solid #3b82f6;
    border-radius: 14px;
    padding: 20px 22px;
    min-height: 140px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6);
}
.lobby-card.orange { border-color: #ff8a3d; }
.lobby-head { display: flex; justify-content: space-between; align-items: center; }
.lobby-name { font-size: 19px; font-weight: 700; color: #ffffff; }
.lobby-icon { font-size: 28px; }
.lobby-text { color: #ffffff; font-size: 15px; line-height: 1.6; margin-top: 10px; }
.lobby-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
.lobby-steps { display: flex; flex-direction: column; gap: 12px; margin-bottom: 12px; }
.lobby-step {
    display: flex; align-items: center; gap: 14px; color: #ffffff; font-size: 17px;
    background: rgba(5, 12, 30, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 12px;
    padding: 10px 16px;
    width: fit-content;
    max-width: 100%;
}
.lobby-num {
    width: 36px; height: 36px; border-radius: 50%; border: 2px solid #ff8a3d;
    background: rgba(10, 25, 55, 0.95);
    display: flex; align-items: center; justify-content: center; font-weight: 700; flex-shrink: 0;
}
.lobby-num.blue { border-color: #60a5fa; }
@media (max-width: 900px) { .lobby-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 600px) { .lobby-grid { grid-template-columns: 1fr; } }
</style>
"""

BACKGROUND_CSS = """
<style>
.stApp {
    background-image: url("data:image/jpeg;base64,__BG_DATA__");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 100% !important;
    width: 100%;
    background: rgba(8, 20, 45, 0.82);
    padding: 2.5rem 4rem 3rem 4rem;
    margin: 0;
    min-height: 100vh;
    box-sizing: border-box;
    backdrop-filter: blur(6px);
}
section[data-testid="stSidebar"] {
    background: rgba(5, 14, 33, 0.97);
    border-right: 1px solid #ff6b1a55;
}
h1, h2, h3, h4, p, label, li, .stMarkdown, .stCaption,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"],
[data-testid="stWidgetLabel"] p {
    color: #ffffff !important;
}
.stButton > button[kind="primary"] {
    background: #ff6b1a;
    border: none;
    color: #ffffff;
    font-weight: 600;
    padding: 0.6rem 2rem;
}
.stButton > button[kind="primary"]:hover {
    background: #ff8a4c;
}
@media (max-width: 700px) {
    .block-container { padding: 1.5rem 1rem; }
}
</style>
"""

CARD_CSS = (
    "<style>"
    "@keyframes pulse { 0% { opacity: 0.45; } 50% { opacity: 1; } 100% { opacity: 0.45; } }"
    "@keyframes glow { 0% { box-shadow: 0 0 6px #ff6b1a; } 50% { box-shadow: 0 0 24px #ff6b1a; } 100% { box-shadow: 0 0 6px #ff6b1a; } }"
    ".mcards { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }"
    ".mcard { background: #0f2344; border: 1px solid #ffffff33; border-radius: 12px; padding: 12px 8px; text-align: center; }"
    ".mcard.scan { animation: pulse 0.8s ease-in-out infinite; border-color: #ff6b1a; }"
    ".mcard.done { border-color: #ff6b1a; }"
    ".mcard.best { animation: glow 1.4s ease-in-out infinite; border-color: #ffa54d; }"
    ".mname { font-size: 13px; color: #cfd8e6; min-height: 32px; }"
    ".mscore { font-size: 22px; font-weight: 700; color: #ffffff; margin-top: 6px; }"
    ".mbar { height: 8px; background: #ffffff22; border-radius: 6px; overflow: hidden; margin-top: 8px; }"
    ".mfill { height: 100%; background: linear-gradient(90deg, #ff6b1a, #ffa54d); transition: width 0.5s ease; }"
    "@media (max-width: 700px) { .mcards { grid-template-columns: repeat(2, 1fr); } }"
    "</style>"
)

EVAL_CSS = (
    "<style>"
    ".eval-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 8px; }"
    ".eval-card { background: #0f2344; border: 1px solid #ff6b1a; border-radius: 14px; padding: 16px 12px; text-align: center; }"
    ".eval-label { color: #cfd8e6; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; }"
    ".eval-value { color: #ffffff; font-size: 30px; font-weight: 700; margin-top: 6px; }"
    ".eval-unit { color: #ffa54d; font-size: 13px; margin-top: 2px; }"
    ".eval-note { color: #cfd8e6; font-size: 13px; margin-top: 10px; }"
    "@media (max-width: 700px) { .eval-grid { grid-template-columns: 1fr; } }"
    "</style>"
)


def now_str(tz_name=APP_TZ):
    return datetime.now(ZoneInfo(tz_name)).strftime("%A, %d %B %Y, %H:%M:%S")


def today_local():
    return datetime.now(ZoneInfo(APP_TZ)).date()


@st.cache_data
def _encode_image(image_file):
    return base64.b64encode(Path(image_file).read_bytes()).decode()


def set_background(image_file, overlay=0.0):
    if not Path(image_file).exists():
        return
    data = _encode_image(image_file)
    css = BACKGROUND_CSS.replace("__BG_DATA__", data)
    if overlay:
        grad = "linear-gradient(rgba(5, 12, 30, %s), rgba(5, 12, 30, %s)), " % (overlay, overlay)
        css = css.replace("background-image: url(", "background-image: " + grad + "url(", 1)
    st.markdown(css, unsafe_allow_html=True)


def clock_widget():
    if not st.session_state.get("show_clock", True):
        return
    zone_label = st.session_state.get("clock_zone", "Amman (Jordan)")
    tz_name = CLOCK_ZONES[zone_label]
    html = """
<div style="background:#0f2344;border:1px solid #ff6b1a;border-radius:12px;
            padding:10px 14px;color:#ffffff;font:600 14px system-ui,sans-serif;line-height:1.5;">
  <div id="clk-date"></div>
  <div id="clk-time"></div>
</div>
<script>
  const tz = "__TZ__";
  const label = "__LABEL__";
  const dateFmt = new Intl.DateTimeFormat('en-GB', {
    timeZone: tz, weekday: 'long', day: '2-digit', month: 'long', year: 'numeric'
  });
  const timeFmt = new Intl.DateTimeFormat('en-GB', {
    timeZone: tz, hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
  });
  function tick() {
    const now = new Date();
    document.getElementById('clk-date').textContent = '🗓️ ' + dateFmt.format(now);
    document.getElementById('clk-time').textContent = '🕒 ' + timeFmt.format(now) + ' (' + label + ')';
  }
  tick();
  setInterval(tick, 1000);
</script>
"""
    html = html.replace("__TZ__", tz_name).replace("__LABEL__", zone_label)
    components.html(html, height=105)


def admin_login():
    with st.sidebar:
        if st.session_state.get("is_admin"):
            st.success("🔓 Admin mode")
            if st.button("Log out admin"):
                st.session_state.is_admin = False
                st.rerun()
            return
        with st.expander("🔒 Admin login"):
            pw = st.text_input("Admin password", type="password", key="admin_pw")
            if st.button("Log in as admin"):
                try:
                    expected = str(st.secrets.get("ADMIN_PASSWORD", ""))
                except Exception:
                    expected = ""
                if expected and hmac.compare_digest(expected, pw):
                    st.session_state.is_admin = True
                    st.rerun()
                else:
                    st.error("Wrong password.")


def go_to_app():
    st.session_state.nav = "Study app"


def render_lobby():
    st.markdown(LOBBY_CSS, unsafe_allow_html=True)
    st.markdown('<div class="lobby-title">About Study Smarter</div>', unsafe_allow_html=True)
    st.markdown('<div class="lobby-sub">' + SUBTITLE + "</div>", unsafe_allow_html=True)

    st.button("Open Study Smarter", type="primary", on_click=go_to_app)

    html = '<div class="lobby-section">Features</div><div class="lobby-grid">'
    for i, (title, text) in enumerate(APP_INFO):
        color = "orange" if i == 0 else "blue"
        dot = "#ff7a1a" if i == 0 else "#3b82f6"
        html += (
            '<div class="lobby-card ' + color + '">'
            '<div class="lobby-head">'
            '<div class="lobby-name"><span class="lobby-dot" style="background:' + dot + '"></span>' + title + "</div>"
            '<div class="lobby-icon">' + LOBBY_ICONS[i] + "</div>"
            "</div>"
            '<div class="lobby-text">' + text + "</div>"
            "</div>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    html = '<div class="lobby-section">How it works</div><div class="lobby-steps">'
    for n, step in enumerate(HOW_IT_WORKS, 1):
        circle = "lobby-num" if n % 2 else "lobby-num blue"
        html += '<div class="lobby-step"><div class="' + circle + '">' + str(n) + "</div>" + step + "</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    html = '<div class="lobby-section">What\'s coming next</div><div class="lobby-grid">'
    for i, (title, text) in enumerate(ROADMAP_NEXT):
        dot = "#ff7a1a" if i % 2 == 0 else "#3b82f6"
        html += (
            '<div class="lobby-card">'
            '<div class="lobby-name"><span class="lobby-dot" style="background:' + dot + '"></span>' + title + "</div>"
            '<div class="lobby-text">' + text + "</div>"
            "</div>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    st.caption("This is a prototype trained on synthetic data. It shows patterns, not guaranteed results.")


def render_cards(names, scores, states, stage_text, pct):
    # states: 0 waiting, 1 scanning, 2 revealed, 3 best
    parts = [
        CARD_CSS,
        '<div style="color:#ffffff;font-size:16px;margin-bottom:10px;">' + stage_text + "</div>",
        '<div style="background:#ffffff22;border-radius:8px;height:10px;overflow:hidden;margin-bottom:14px;">'
        '<div style="width:' + str(pct) + '%;height:100%;background:linear-gradient(90deg,#ff6b1a,#ffa54d);transition:width 0.3s ease;"></div></div>',
        '<div class="mcards">',
    ]
    for i, name in enumerate(names):
        state = states[i]
        if state == 0:
            cls, score_text, width = "mcard", "–", 0
        elif state == 1:
            cls, score_text, width = "mcard scan", "testing...", 0
        elif state == 2:
            cls, score_text, width = "mcard done", "%.1f" % scores[i], scores[i]
        else:
            cls, score_text, width = "mcard best", "%.1f" % scores[i], scores[i]
        width = max(0, min(100, float(width)))
        parts.append(
            '<div class="' + cls + '">'
            '<div class="mname">' + name + "</div>"
            '<div class="mscore">' + score_text + "</div>"
            '<div class="mbar"><div class="mfill" style="width:' + str(round(width, 1)) + '%;"></div></div>'
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def performance_level(mark):
    if mark >= 80:
        return "Excellent", "🌟", "Your habits point to a strong result. Keep what's working and stay consistent."
    elif mark >= 65:
        return "Good", "👍", "There's clear room to improve. Switching to the recommended method can close part of the gap."
    else:
        return "Needs work", "💪", "The predicted marks are low. Combine the recommended method with the habit changes below, and ask a teacher or classmate for help with difficult topics."


def exam_advice(days, best_key):
    if days < 0:
        return "Your exam date has passed. Set a new date to plan for your next exam."
    if days == 0:
        return "Your exam is today. Do light review only and get a good night's sleep."
    if days <= 7:
        text = ("Final week: do practice tests every day, then short reviews of the topics you got wrong. "
                "Sleep matters more than extra hours now.")
    elif days <= 21:
        text = ("Mid-stage: alternate practice tests and reading notes. "
                "Spend more time on the topics you find hardest.")
    else:
        text = ("Early stage: build a steady routine with your recommended method and cover the full syllabus once.")
    if days <= 14 and best_key != "practice_tests":
        text += " Add one practice test session each week alongside your recommended method."
    return text


@st.cache_resource
def load_files():
    model = keras.models.load_model(MODEL_FILE)
    scaler = joblib.load("scaler.pkl")
    return model, scaler


model, scaler = load_files()


def preprocess(d):
    numeric = scaler.transform(d[NUM])
    onehot = (pd.get_dummies(d["method"])
                .reindex(columns=METHODS, fill_value=0)
                .values.astype(float))
    return np.hstack([numeric, onehot]).astype("float32")


def predict_methods(student):
    rows = pd.DataFrame([{**student, "method": m} for m in METHODS])
    return np.clip(model.predict(preprocess(rows), verbose=0).flatten(), 0, 100)


def build_scenarios(student):
    changes = [
        ("Sleeping closer to 8 hours", {"sleep_hours": 8.0}),
        ("Lowering distraction by 3 points", {"distraction": max(0, student["distraction"] - 3)}),
        ("Adding 5 study hours per week", {"study_hours": min(MAX_STUDY_HOURS, student["study_hours"] + 5)}),
        ("Raising attendance by 10 points", {"attendance": min(100, student["attendance"] + 10)}),
        ("Raising previous GPA by 0.5", {"prev_gpa": min(4.0, student["prev_gpa"] + 0.5)}),
    ]
    scenarios = [("base", {})]
    for label, change in changes:
        if any(student[k] != v for k, v in change.items()):
            scenarios.append((label, change))
    return scenarios


def predictive_tips(student):
    scenarios = build_scenarios(student)
    rows = []
    for _, change in scenarios:
        for m in METHODS:
            rows.append({**student, **change, "method": m})
    preds = np.clip(model.predict(preprocess(pd.DataFrame(rows)), verbose=0).flatten(), 0, 100)
    n = len(METHODS)
    blocks = [preds[i * n:(i + 1) * n] for i in range(len(scenarios))]

    base_best = float(blocks[0].max())
    gains = []
    for (label, _), block in zip(scenarios[1:], blocks[1:]):
        new_best = float(block.max())
        gains.append((label, base_best, new_best, new_best - base_best))
    gains.sort(key=lambda g: g[3], reverse=True)
    return [g for g in gains if g[3] >= 0.5]


def build_weekly_plan(student, results, days_to_exam):
    best_key = results.iloc[0]["key"]
    second_key = results.iloc[1]["key"]
    names = dict(zip(results["key"], results["Study method"]))
    start = today_local()
    study_days = 6
    daily_min = student["study_hours"] * 60 / study_days
    max_session = 45 if student["distraction"] >= 7 else 90

    if student["sleep_hours"] < 7:
        tip_sleep = "Stop studying 1 hour before bed. Your sleep is under 7 hours."
    else:
        tip_sleep = None

    rows = []
    for i in range(7):
        day = start + timedelta(days=i)
        date_label = day.strftime("%a %d %b")
        if i == 6:
            rows.append({
                "Date": date_label,
                "Focus method": "Rest / light review",
                "Planned study": "0 min",
                "Sessions": "-",
                "Tip": "Rest and skim your notes lightly.",
            })
            continue

        method_key = best_key if i % 2 == 0 else second_key
        if days_to_exam is not None and 0 <= days_to_exam <= 14 and i % 3 == 2:
            method_key = "practice_tests"

        minutes = round(daily_min)
        sessions = max(1, math.ceil(minutes / max_session))
        per_session = round(minutes / sessions)

        if tip_sleep:
            tip = tip_sleep
        elif student["distraction"] >= 7:
            tip = "Put your phone in another room and study in short blocks."
        else:
            tip = "Take a 10-minute break after each session."

        rows.append({
            "Date": date_label,
            "Focus method": names[method_key],
            "Planned study": f"{minutes} min",
            "Sessions": f"{sessions} × {per_session} min",
            "Tip": tip,
        })
    return pd.DataFrame(rows)


# ---------- Recommendation history (CSV) ----------

def load_history():
    """Return saved history with exactly HISTORY_COLS, tolerating missing or empty files."""
    path = Path(HISTORY_FILE)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=HISTORY_COLS)
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=HISTORY_COLS)
    return df.reindex(columns=HISTORY_COLS)


def save_history(row):
    with _history_lock:
        path = Path(HISTORY_FILE)
        df_new = pd.DataFrame([row], columns=HISTORY_COLS)
        if path.exists() and path.stat().st_size > 0:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            if header != HISTORY_COLS:
                load_history().to_csv(path, index=False)
            df_new.to_csv(path, mode="a", header=False, index=False)
        else:
            df_new.to_csv(path, index=False)


def delete_student_history(student_name):
    with _history_lock:
        df = load_history()
        df = df[df["student"] != student_name]
        df.to_csv(HISTORY_FILE, index=False)


# ---------- Real results database (SQLite) ----------

def get_db():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS actual_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            student TEXT,
            study_hours REAL,
            sleep_hours REAL,
            attendance REAL,
            prev_gpa REAL,
            distraction REAL,
            method TEXT,
            marks REAL
        )
    """)
    return conn


def save_actual_result(row):
    with _history_lock:
        conn = get_db()
        cols = ", ".join(row.keys())
        placeholders = ", ".join("?" for _ in row)
        conn.execute(
            f"INSERT INTO actual_results ({cols}) VALUES ({placeholders})",
            list(row.values()),
        )
        conn.commit()
        conn.close()


def load_actual_results():
    with _history_lock:
        conn = get_db()
        df = pd.read_sql_query("SELECT * FROM actual_results", conn)
        conn.close()
    return df


def retrain_model():
    """Fine-tune a copy of the model on students.csv plus saved real results.
    The new model is kept only if it is not worse on held-out real results."""
    saved = load_actual_results()
    if len(saved) < MIN_NEW_ROWS:
        return False, f"Need at least {MIN_NEW_ROWS} saved real results. You have {len(saved)}."

    saved = saved[ACTUAL_COLS].dropna()
    if len(saved) < MIN_NEW_ROWS:
        return False, f"Need at least {MIN_NEW_ROWS} complete results. You have {len(saved)}."

    base = pd.read_csv("students.csv")[ACTUAL_COLS]

    real_train, real_val = train_test_split(saved, test_size=0.2, random_state=42)
    train_df = pd.concat([base, real_train], ignore_index=True)

    X_val = preprocess(real_val)
    y_val = real_val["marks"].values

    old_pred = np.clip(model.predict(X_val, verbose=0).flatten(), 0, 100)
    old_mae = mean_absolute_error(y_val, old_pred)

    candidate = keras.models.load_model(MODEL_FILE)
    candidate.fit(
        preprocess(train_df), train_df["marks"].values,
        epochs=RETRAIN_EPOCHS, batch_size=32, verbose=0,
    )

    new_pred = np.clip(candidate.predict(X_val, verbose=0).flatten(), 0, 100)
    new_mae = mean_absolute_error(y_val, new_pred)

    if new_mae > old_mae:
        return False, (f"New model was not better (MAE {new_mae:.2f} vs {old_mae:.2f}). "
                       "Kept the current model.")

    # Write to a temp file first, then replace, so the app never reads a half-written model.
    tmp_file = MODEL_FILE + ".tmp.keras"
    candidate.save(tmp_file)
    os.replace(tmp_file, MODEL_FILE)
    return True, (f"Model updated. MAE went from {old_mae:.2f} to {new_mae:.2f} "
                  f"on {len(real_val)} held-out real results.")


# ---------- Sidebar and teacher view ----------

def render_sidebar_features():
    with st.sidebar:
        with st.expander("✨ Features", expanded=False):
            st.markdown("**What's live**")
            for title, text in ROADMAP_LIVE:
                st.markdown("**🟢 " + title + "**  \n" + text)
            st.markdown("**What's coming next**")
            for title, text in ROADMAP_NEXT:
                st.markdown("**🟠 " + title + "**  \n" + text)


def render_sidebar_profiles():
    with st.sidebar:
        history = load_history()
        count = int(history["student"].nunique()) if not history.empty else 0
        with st.expander("👥 Saved profiles (" + str(count) + ")", expanded=False):
            if history.empty:
                st.caption("No saved profiles yet. They appear here after a student saves a recommendation.")
                return
            for name in sorted(history["student"].dropna().unique().tolist()):
                rows = history[history["student"] == name].iloc[::-1]
                st.markdown("**👤 " + str(name) + "** · " + str(len(rows)) + " saved")
                for _, r in rows.iterrows():
                    st.markdown(
                        "- " + str(r["timestamp"]) + " → " + str(r["best_method"])
                        + " (" + str(r["best_mark"]) + ")"
                    )


def render_retrain():
    st.markdown("## Retrain model")
    n_real = len(load_actual_results())
    st.write(f"Saved real results available for training: **{n_real}** (minimum {MIN_NEW_ROWS} needed).")
    st.caption("Only the admin can retrain. The new model replaces the current one only if it performs at least as well.")
    if st.button("Retrain model with saved results"):
        with st.spinner("Retraining. This may take a while..."):
            ok, msg = retrain_model()
        if ok:
            load_files.clear()        # drop the cached old model
            get_model_metrics.clear() # drop cached evaluation metrics
            st.session_state["retrain_msg"] = msg
            st.rerun()
        else:
            st.warning(msg)
    if "retrain_msg" in st.session_state:
        st.success(st.session_state.pop("retrain_msg"))


def render_teacher_view():
    st.markdown("<h1>👩‍🏫 Teacher view</h1>", unsafe_allow_html=True)
    st.write("All users who have saved results. Only the admin sees this page.")

    history = load_history()

    st.markdown("**Users:**")
    user_rows = []
    if not history.empty:
        for uname in sorted(history["student"].dropna().unique().tolist()):
            count = int((history["student"] == uname).sum())
            user_rows.append({
                "Name": uname,
                "Saved recommendations": count,
            })
    if user_rows:
        st.dataframe(pd.DataFrame(user_rows), hide_index=True)
    else:
        st.info("No users have saved results yet.")

    render_retrain()

    if history.empty:
        return

    df = history.copy()
    df["best_mark"] = pd.to_numeric(df["best_mark"], errors="coerce")
    df["worst_mark"] = pd.to_numeric(df["worst_mark"], errors="coerce")
    # Rows are appended in time order, so file order is chronological.

    latest = df.groupby("student").tail(1)
    per_student = (
        df.groupby("student")
        .agg(avg_best=("best_mark", "mean"))
        .round(1)
        .reset_index()
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Students with results", int(df["student"].nunique()))
    c2.metric("Recommendations saved", len(df))
    c3.metric("Class average best mark", f"{df['best_mark'].mean():.1f}")

    st.markdown("**Latest result per student:**")
    st.dataframe(
        latest[["student", "timestamp", "best_method", "best_mark",
                "worst_method", "worst_mark", "days_to_exam"]]
        .sort_values("student"),
        hide_index=True,
    )

    st.markdown("**Average best mark per student:**")
    st.bar_chart(per_student.set_index("student")["avg_best"])

    st.markdown("**Most recommended methods across the class:**")
    counts = (
        df["best_method"]
        .value_counts()
        .rename_axis("Study method")
        .reset_index(name="Times recommended")
    )
    st.dataframe(counts, hide_index=True)


@st.cache_data
def get_model_metrics():
    df_all = pd.read_csv("students.csv")
    _, test_df = train_test_split(df_all, test_size=0.2, random_state=42)
    y_true = test_df["marks"].values
    y_pred = np.clip(model.predict(preprocess(test_df), verbose=0).flatten(), 0, 100)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(len(test_df)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ---------- Page setup ----------
if "nav" not in st.session_state:
    st.session_state.nav = "Lobby"

admin_login()
IS_ADMIN = st.session_state.get("is_admin", False)

nav_options = ["Lobby", "Study app"]
if IS_ADMIN:
    nav_options.append("Teacher view")
if st.session_state.nav not in nav_options:
    st.session_state.nav = "Lobby"

with st.sidebar:
    st.markdown("## 🎓 Menu")
    st.radio("Go to", nav_options, key="nav")

if IS_ADMIN:
    render_sidebar_profiles()
render_sidebar_features()

# ---------- Lobby ----------
if st.session_state.nav == "Lobby":
    set_background(LOBBY_BG, overlay=0.7)
    render_lobby()
    st.stop()

set_background(APP_BG)

# ---------- Teacher view (admin only) ----------
if st.session_state.nav == "Teacher view" and IS_ADMIN:
    render_teacher_view()
    st.stop()

# ---------- Study app ----------
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.markdown("<h1>" + TITLE + "</h1>", unsafe_allow_html=True)
st.write(SUBTITLE)

with st.expander("🕒 Clock settings", expanded=False):
    st.toggle("Show clock", value=True, key="show_clock")
    st.selectbox("Clock time zone", list(CLOCK_ZONES.keys()), key="clock_zone")
clock_widget()

student_name = st.text_input(
    "Your name (your results are saved under this name)",
    placeholder="Type your name",
).strip() or "Student"

col1, col2 = st.columns(2)
with col1:
    study_hours = st.number_input(
        "Study hours per week",
        min_value=2,
        max_value=MAX_STUDY_HOURS,
        value=10,
        step=1,
    )
    sleep_hours = st.number_input(
        "Sleep hours per night",
        min_value=4.0,
        max_value=10.0,
        value=7.0,
        step=0.5,
        format="%.1f",
    )
    attendance = st.number_input(
        "Attendance (%)",
        min_value=50,
        max_value=100,
        value=80,
        step=1,
    )
with col2:
    prev_gpa = st.number_input(
        "Previous GPA",
        min_value=1.5,
        max_value=4.0,
        value=3.0,
        step=0.1,
        format="%.1f",
    )
    distraction = st.number_input(
        "Distraction level (0 = none, 10 = very high)",
        min_value=0,
        max_value=10,
        value=5,
        step=1,
    )

exam_date = st.date_input("Exam date", value=today_local() + timedelta(days=30))
days_to_exam = (exam_date - today_local()).days

if days_to_exam < 0:
    st.caption("Your exam date has passed.")
elif days_to_exam == 0:
    st.caption("Your exam is today.")
else:
    st.caption(f"{days_to_exam} days until your exam.")

if st.button("Recommend a study method", type="primary"):
    generated_at = now_str()
    student = {
        "study_hours": study_hours,
        "sleep_hours": sleep_hours,
        "attendance": attendance,
        "prev_gpa": prev_gpa,
        "distraction": distraction,
    }

    names = [m.replace("_", " ").title() for m in METHODS]
    scores = predict_methods(student)
    best_idx = int(np.argmax(scores))
    states = [0] * len(METHODS)

    slot = st.empty()
    slot.markdown(render_cards(names, scores, states, "Loading your study profile...", 0), unsafe_allow_html=True)
    time.sleep(0.6)

    for i in range(len(METHODS)):
        states[i] = 1
        slot.markdown(render_cards(names, scores, states, "Testing " + names[i] + "...", i * 20), unsafe_allow_html=True)
        time.sleep(0.5)
        states[i] = 2
        slot.markdown(render_cards(names, scores, states, "Predicted marks for " + names[i], (i + 1) * 20), unsafe_allow_html=True)
        time.sleep(0.3)

    states[best_idx] = 3
    slot.markdown(render_cards(names, scores, states, "Best method found", 100), unsafe_allow_html=True)
    time.sleep(0.8)

    results = pd.DataFrame({
        "key": METHODS,
        "Study method": names,
        "Predicted marks": scores.round(1),
    }).sort_values("Predicted marks", ascending=False).reset_index(drop=True)

    best = results.iloc[0]
    worst = results.iloc[-1]
    best_mark = float(best["Predicted marks"])
    worst_mark = float(worst["Predicted marks"])
    gap = round(best_mark - worst_mark, 1)

    m1, m2 = st.columns(2)
    m1.metric("Best predicted marks", f"{best_mark:.1f}")
    m2.metric("Gap between best and worst method", f"{gap:.1f} marks")
    st.caption("Recommendation generated on " + generated_at + " for " + student_name)

    label, icon, level_text = performance_level(best_mark)
    st.success(icon + " **" + label + ".** Recommended method: **" + best["Study method"] + "**")
    st.write(level_text)

    st.markdown("**What would change your predicted marks:**")
    tips = predictive_tips(student)
    if tips:
        for name, base, new, gain in tips[:3]:
            st.markdown(
                f"- {name}: predicted best marks rise from {base:.1f} to {new:.1f} (+{gain:.1f})"
            )
        st.caption("These are model estimates from changing one habit at a time, not guaranteed results.")
    else:
        st.write("Your inputs already sit near the model's best settings, so the biggest gain now comes from using the recommended method consistently.")

    st.markdown("**Exam countdown advice:**")
    st.info(exam_advice(days_to_exam, best["key"]))

    st.info("**How to use " + best["Study method"] + ":** " + METHOD_ADVICE[best["key"]])
    st.warning(
        "**Avoid relying on " + worst["Study method"] + " alone.** It has the lowest predicted marks, "
        + f"{gap:.1f} marks below your best method."
    )

    st.markdown("**Your weekly study plan (starting today):**")
    plan_df = build_weekly_plan(student, results, days_to_exam)
    st.dataframe(plan_df, hide_index=True)

    if best_mark >= 80:
        st.balloons()
    else:
        st.snow()

    st.bar_chart(results.set_index("Study method")["Predicted marks"])
    st.dataframe(results.drop(columns="key"), hide_index=True)

    save_history({
        "timestamp": generated_at,
        "student": student_name,
        "study_hours": study_hours,
        "sleep_hours": sleep_hours,
        "attendance": attendance,
        "prev_gpa": prev_gpa,
        "distraction": distraction,
        "best_method": best["Study method"],
        "best_mark": round(best_mark, 1),
        "worst_method": worst["Study method"],
        "worst_mark": round(worst_mark, 1),
        "exam_date": exam_date.isoformat(),
        "days_to_exam": days_to_exam,
    })
    st.success("Saved to history.")

    # Remember this recommendation so the real-result form (outside this block) can use it.
    st.session_state["last_rec"] = {
        "names": names,
        "student_name": student_name,
        "inputs": {
            "study_hours": study_hours,
            "sleep_hours": sleep_hours,
            "attendance": attendance,
            "prev_gpa": prev_gpa,
            "distraction": distraction,
        },
    }

# The form is outside the button block, because Streamlit reruns the script
# when the form is submitted and st.button would then return False.
last_rec = st.session_state.get("last_rec")
if last_rec:
    st.markdown("### Record your real result")
    st.caption("After your exam, enter your actual mark. This helps the model learn.")
    with st.form("actual_result_form"):
        used_method = st.selectbox("Which method did you mainly use?", last_rec["names"])
        actual_mark = st.number_input("Your actual exam mark (0-100)", 0.0, 100.0, 70.0, 0.5)
        submitted = st.form_submit_button("Save my real result")
    if submitted:
        method_key = METHODS[last_rec["names"].index(used_method)]
        save_actual_result({
            "created_at": now_str(),
            "student": last_rec["student_name"],
            **last_rec["inputs"],
            "method": method_key,
            "marks": float(actual_mark),
        })
        st.session_state["last_rec"] = None  # prevents duplicate saves from the same recommendation
        st.success("Real result saved. Thank you!")

st.markdown("## Study history")

history = load_history()
student_history = history[history["student"] == student_name] if not history.empty else history

if student_history.empty:
    st.write("No saved recommendations yet for " + student_name + ". Click the button above to create the first one.")
else:
    st.markdown("**Predicted best marks over time:**")
    st.line_chart(student_history.set_index("timestamp")["best_mark"])

    st.markdown("**Your saved recommendations:**")
    st.dataframe(
        student_history[["timestamp", "best_method", "best_mark", "worst_method", "worst_mark",
                         "study_hours", "sleep_hours", "distraction", "days_to_exam"]]
        .iloc[::-1],
        hide_index=True,
    )

    if IS_ADMIN and st.button("Clear history for " + student_name):
        delete_student_history(student_name)
        st.rerun()

st.markdown("## Model performance")

if Path("students.csv").exists():
    m = get_model_metrics()
    st.markdown(
        EVAL_CSS
        + '<div class="eval-grid">'
        + '<div class="eval-card"><div class="eval-label">MAE</div>'
        + '<div class="eval-value">' + f"{m['MAE']:.2f}" + "</div>"
        + '<div class="eval-unit">average error in marks</div></div>'
        + '<div class="eval-card"><div class="eval-label">RMSE</div>'
        + '<div class="eval-value">' + f"{m['RMSE']:.2f}" + "</div>"
        + '<div class="eval-unit">typical error in marks</div></div>'
        + '<div class="eval-card"><div class="eval-label">R²</div>'
        + '<div class="eval-value">' + f"{m['R2']:.3f}" + "</div>"
        + '<div class="eval-unit">share of variation explained</div></div>'
        + "</div>"
        + '<div class="eval-note">Measured on ' + str(m["n"])
        + " students the model did not train on (20% of the data, held out before training).</div>",
        unsafe_allow_html=True,
    )

    chart_df = pd.DataFrame({"Actual marks": m["y_true"], "Predicted marks": m["y_pred"]})
    st.scatter_chart(chart_df, x="Actual marks", y="Predicted marks", color="#ff6b1a")
else:
    st.write("Upload students.csv to the repository to show model performance.")

st.caption("This is a prototype trained on synthetic data. It shows patterns, not guaranteed results.")
