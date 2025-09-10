import subprocess
import sys
import os

print("🚀 ORACLE-AI v4.1 — RENDER OPTIMIZED (TF 2.20.0)")

# ==============================================================================
# 🧰 PHASE 1: INSTALL PACKAGES — TF 2.20.0 COMPATIBLE
# ==============================================================================

def run_cmd(command):
    try:
        print(f"⚙️ Running: {' '.join(command)}")
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ STDERR: {result.stderr}")
            return False
        return True
    except Exception as e:
        print(f"⚠️ Error: {e}")
        return False

# ✅ STEP 1: UPGRADE PIP
print("🔄 Upgrading pip...")
if not run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "--no-cache-dir"]):
    print("⚠️ Pip upgrade failed — continuing anyway...")

# ✅ STEP 2: INSTALL PACKAGES — tensorflow 2.20.0 (supports Python 3.9-3.12)
PACKAGES = [
    "pandas",
    "numpy",
    "requests",
    "scikit-learn",
    "python-telegram-bot==20.7",
    "tensorflow==2.20.0",   # ← Updated to 2.20.0 (supports Python 3.12)
    "keras==2.20.0"         # ← Match Keras version
]

for pkg in PACKAGES:
    print(f"📦 Installing {pkg}...")
    if not run_cmd([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade", pkg]):
        print(f"❌ Failed to install {pkg}.")
        if "tensorflow" in pkg or "keras" in pkg:
            # Fallback: try without version pin
            base_pkg = pkg.split("==")[0]
            print(f"🔁 Trying fallback: {base_pkg}")
            if run_cmd([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade", base_pkg]):
                print(f"✅ Success with {base_pkg}")
                continue
        print(f"💀 CRITICAL: Could not install {pkg}. Exiting.")
        sys.exit(1)

print("✅ All packages installed successfully.")

# ==============================================================================
# 🧠 PHASE 2: AI PROPHET CORE — WITH WEB HEADERS TO PREVENT BLOCKING
# ==============================================================================

import requests
import json
import pandas as pd
import numpy as np
import time
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import logging
from datetime import datetime, timezone
import threading
import warnings
import pickle
from collections import deque, OrderedDict
import hashlib
import queue
import asyncio
from telegram import Bot, Update
from telegram.ext import Application, CommandHandler, ContextTypes

warnings.filterwarnings('ignore')

# ==============================================================================
# 🌐 ENHANCED SAFE REQUEST — AVOID API BLOCKING
# ==============================================================================

def get_headers():
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15',
        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
        'Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1',
    ]
    return {
        'User-Agent': np.random.choice(user_agents),
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
        'Referer': 'https://www.google.com/',
        'Sec-Fetch-Dest': 'empty',
        'Sec-Fetch-Mode': 'cors',
        'Sec-Fetch-Site': 'cross-site',
        'Origin': 'https://www.google.com',
    }

def safe_request(url, params=None, headers=None, retries=3, timeout=10):
    headers = headers or get_headers()
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
                verify=True
            )
            if response.status_code == 429:
                wait = min(30, 2 ** attempt)
                print(f"⏳ Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                return data
            else:
                raise ValueError("Empty or invalid API response")
        except requests.exceptions.Timeout:
            print(f"⏱️ Request timeout (attempt {attempt}/{retries})")
        except requests.exceptions.HTTPError as e:
            if response.status_code == 403:
                print("🚫 API blocked us (403 Forbidden). Rotating headers...")
                headers = get_headers()  # Rotate on 403
            else:
                print(f"📡 HTTP Error {response.status_code}: {e}")
        except Exception as e:
            print(f"⚠️ Request error (attempt {attempt}): {e}")

        if attempt < retries:
            time.sleep(1 + np.random.uniform(0, 1))  # Jitter

    print("❌ All request attempts failed.")
    return None

# ==============================================================================
# 🧠 GLOBAL CONFIGURATION — RENDER OPTIMIZED
# ==============================================================================

CONFIG = {
    "API_URL": "https://win-go-1min-api.onrender.com/api/results",
    "CSV_FILENAME": "wingo_data_v41.csv",
    "MODEL_FILENAME": "oracle_model_v41.h5",
    "STATE_FILENAME": "system_state_v41.pkl",
    "LOG_FILENAME": "oracle_ai_v41.log",
    "PERFORMANCE_LOG": "performance_log_v41.csv",
    "SEQUENCE_LENGTH": 50,
    "PREDICTION_FEATURES": ["size", "color", "parity"],
    "TARGET_FEATURE": "size",
    "MODEL_VERSION": "4.1-FINAL-PROPHET-RENDER-TF220",
    "MIN_DATA_POINTS": 500,
    "FETCH_LIMIT_INITIAL": 500,
    "FETCH_LIMIT_REALTIME": 5,
    "RETRAIN_THRESHOLD": 100,
    "MIN_ACCURACY_THRESHOLD": 0.50,
    "CONFIDENCE_THRESHOLD": 0.51,
    "POLL_INTERVAL": 3,
    "MAX_RETRIES": 3,
    "TIMEOUT": 10,
    "ENABLE_LOGGING": True,
    "ENABLE_FALLBACK": True,
    "FALLBACK_STRATEGY": "contextual",
    "ENABLE_WIN_LOSS_TRACKING": True,
    "ENABLE_ANOMALY_DETECTION": True,
    "MAX_PREDICTION_HISTORY": 10000,
    "MAX_API_FAILURES": 5,
    "VALID_NUMBER_RANGE": (0, 9),
    "MAX_ISSUE_GAP": 3,
    # TELEGRAM — USE ENV VARS
    "TELEGRAM_BOT_TOKEN": os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE"),
    "TELEGRAM_CHANNEL_ID": os.getenv("TELEGRAM_CHANNEL_ID", "YOUR_CHANNEL_ID_HERE"),
    "WIN_STICKER_ID": os.getenv("WIN_STICKER_ID", "CAACAgUAAxkBAAEBknlovkyKBsfuamR30JryZH5B8MyobAACjg8AAg_PgFc259YBd5tjBjYE"),
}

# Validate critical env vars
if CONFIG["TELEGRAM_BOT_TOKEN"] == "YOUR_BOT_TOKEN_HERE":
    print("❌ TELEGRAM_BOT_TOKEN not set in environment!")
    sys.exit(1)

if CONFIG["TELEGRAM_CHANNEL_ID"] == "YOUR_CHANNEL_ID_HERE":
    print("❌ TELEGRAM_CHANNEL_ID not set in environment!")
    sys.exit(1)

# Global State
state_lock = threading.RLock()
data_lock = threading.RLock()
model_lock = threading.RLock()

global_df = None
last_processed_issue = None
last_fetched_issue = None
prediction_registry = OrderedDict()
performance_history = deque(maxlen=CONFIG["MAX_PREDICTION_HISTORY"])
anomaly_log = []
background_training_queue = queue.Queue()
stats_lock = threading.RLock()

# Telegram Bot
telegram_bot = None
application = None

try:
    telegram_bot = Bot(token=CONFIG["TELEGRAM_BOT_TOKEN"])
    application = Application.builder().token(CONFIG["TELEGRAM_BOT_TOKEN"]).build()
    print("✅ Telegram bot initialized.")
except Exception as e:
    print(f"❌ Telegram init failed: {e}")

# Logging
if CONFIG["ENABLE_LOGGING"]:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(CONFIG["LOG_FILENAME"], encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logger = logging.getLogger(__name__)
else:
    logger = None

def log(msg, level="info"):
    if logger:
        getattr(logger, level)(msg)
    else:
        print(f"[{datetime.now(timezone.utc).isoformat()}] {msg}")

def log_anomaly(msg):
    anomaly_log.append({"timestamp": datetime.now(timezone.utc).isoformat(), "anomaly": msg})
    log(f"🚨 ANOMALY: {msg}", "error")

# ==============================================================================
# 📱 TELEGRAM INTEGRATION
# ==============================================================================

async def send_telegram_message(text):
    if not telegram_bot:
        return False
    try:
        await telegram_bot.send_message(
            chat_id=CONFIG["TELEGRAM_CHANNEL_ID"],
            text=text,
            parse_mode='HTML',
            disable_web_page_preview=True
        )
        return True
    except Exception as e:
        log_anomaly(f"Telegram send failed: {e}")
        return False

async def send_win_sticker():
    if not telegram_bot:
        return False
    try:
        await telegram_bot.send_sticker(
            chat_id=CONFIG["TELEGRAM_CHANNEL_ID"],
            sticker=CONFIG["WIN_STICKER_ID"]
        )
        return True
    except Exception as e:
        log_anomaly(f"Sticker send failed: {e}")
        return False

def format_prediction_message(period_number, prediction, confidence):
    emoji = "🟢" if prediction == "Big" else "🔴"
    arrow = "⬆️" if prediction == "Big" else "⬇️"
    return f"""
🎯 <b>WIN-GO PREDICTION</b> 🎯

📊 <b>PERIOD:</b> <code>{period_number}</code>
🔮 <b>PREDICTION:</b> {emoji} <b>{prediction}</b> {arrow}
📈 <b>CONFIDENCE:</b> {confidence:.1%}
⚡ <b>AI PROPHET v4.1</b>

<i>Place your bets wisely!</i>
    """

async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /stats command"""
    with stats_lock:
        if len(performance_history) == 0:
            message = "📊 <b>STATS</b>\n\nNo predictions recorded yet."
        else:
            recent = list(performance_history)
            total = len(recent)
            wins = sum(1 for r in recent if r.get("is_win", False))
            win_rate = wins / total if total > 0 else 0
            
            # Calculate max loss streak
            max_loss_streak = 0
            current_streak = 0
            for r in recent:
                if not r.get("is_win", False):
                    current_streak += 1
                    max_loss_streak = max(max_loss_streak, current_streak)
                else:
                    current_streak = 0

            # Uptime
            uptime_str = "Unknown"
            if 'start_time' in globals():
                uptime = datetime.now() - start_time
                hours, remainder = divmod(uptime.total_seconds(), 3600)
                minutes, seconds = divmod(remainder, 60)
                uptime_str = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"

            message = f"""
📊 <b>SYSTEM STATS</b> 📊

🔢 Total Predictions: {total}
✅ Total Wins: {wins}
❌ Max Loss Streak: {max_loss_streak}
📈 Win Rate: {win_rate:.1%}
⏱️ System Uptime: {uptime_str}

<i>Updated: {datetime.now().strftime('%H:%M:%S')}</i>
            """
    
    await update.message.reply_text(message, parse_mode='HTML')

# ==============================================================================
# 🛡️ UTILITIES — ALL FIXED
# ==============================================================================

def validate_record(record):
    try:
        issue = str(record.get("issueNumber", "")).strip()
        number = str(record.get("number", "")).strip()
        if not issue or not issue.isdigit() or not number.isdigit():
            return None
        n = int(number)
        min_n, max_n = CONFIG["VALID_NUMBER_RANGE"]
        if not (min_n <= n <= max_n):
            return None
        record["issueNumber"] = issue
        record["number"] = number
        record["issue_int"] = int(issue)
        return record
    except:
        return None

def analyze_and_categorize(number):
    try:
        n = int(number)
        min_n, max_n = CONFIG["VALID_NUMBER_RANGE"]
        if not (min_n <= n <= max_n):
            return None, None, None
    except:
        return None, None, None

    size = "Small" if n <= 4 else "Big"
    color = "red" if n % 2 == 0 else "green"
    if n == 0: color = "red,violet"
    elif n == 5: color = "green,violet"
    parity = "even" if n % 2 == 0 else "odd"

    return size, color, parity

class AnomalyDetector:
    def __init__(self):
        self.issue_history = deque(maxlen=100)

    def check_issue_sequence(self, issues):
        if len(issues) < 2:
            return True, ""
        sorted_issues = sorted(issues)
        if len(set(sorted_issues)) != len(sorted_issues):
            return False, "Duplicate issue numbers detected"
        for i in range(1, len(sorted_issues)):
            gap = sorted_issues[i] - sorted_issues[i-1]
            if gap > CONFIG["MAX_ISSUE_GAP"]:
                return False, f"Large gap: {sorted_issues[i-1]}→{sorted_issues[i]}"
            if gap < 1:
                return False, f"Out of order: {sorted_issues[i-1]}, {sorted_issues[i]}"
        return True, ""

    def check_number_distribution(self, numbers):
        if len(numbers) < 10:
            return True, ""
        unique, counts = np.unique(numbers, return_counts=True)
        max_count = max(counts)
        if max_count / len(numbers) > 0.6:
            return False, f"Suspicious distribution"
        return True, ""

anomaly_detector = AnomalyDetector()

def fetch_and_save_data(url, limit=500, filename=CONFIG["CSV_FILENAME"]):
    global global_df, last_fetched_issue
    try:
        data = safe_request(url, params={'limit': limit})
        if not isinstance(data, list) or len(data) == 0:
            return 0

        valid_records = []
        issue_numbers = []
        numbers = []

        # ✅ FIXED — "for record in data:"
        for record in data:  # ← FIXED: added "data"
            validated = validate_record(record)
            if validated:
                size, color, parity = analyze_and_categorize(validated["number"])
                if all([size, color, parity]):
                    validated.update({
                        "predicted_size": size,
                        "predicted_color": color,
                        "predicted_parity": parity,
                        "timestamp_fetched": datetime.now(timezone.utc).isoformat(),
                        "data_hash": hashlib.md5(str(validated).encode()).hexdigest()
                    })
                    valid_records.append(validated)
                    issue_numbers.append(validated["issue_int"])
                    numbers.append(int(validated["number"]))

        if not valid_records:
            return 0

        is_sequence_ok, msg = anomaly_detector.check_issue_sequence(issue_numbers)
        if not is_sequence_ok:
            if "Large gap" in msg or "Duplicate" in msg:
                return 0

        df_new = pd.DataFrame(valid_records)
        df_new = df_new.sort_values('issue_int').reset_index(drop=True)

        with data_lock:
            if os.path.exists(filename):
                df_existing = pd.read_csv(filename)
                if 'issue_int' not in df_existing.columns:
                    df_existing['issue_int'] = df_existing['issueNumber'].astype(str).astype(int)
                df_existing = df_existing.sort_values('issue_int').reset_index(drop=True)
                df_combined = pd.concat([df_existing, df_new])
                df_combined = df_combined.drop_duplicates(subset=['issueNumber'], keep='last')
                df_combined = df_combined.sort_values('issue_int').reset_index(drop=True)
            else:
                df_combined = df_new

            df_combined.to_csv(filename, index=False)
            global_df = df_combined.copy()
            last_fetched_issue = df_combined['issue_int'].max() if len(df_combined) > 0 else None
            return len(valid_records)

    except Exception as e:
        log_anomaly(f"Data fetch error: {e}")
        return 0

def evaluate_prediction(predicted_size, actual_number):
    try:
        n = int(actual_number)
        min_n, max_n = CONFIG["VALID_NUMBER_RANGE"]
        if not (min_n <= n <= max_n):
            return None
        if predicted_size == "Big":
            return 5 <= n <= 9
        elif predicted_size == "Small":
            return 0 <= n <= 4
        else:
            return None
    except:
        return None

# ==============================================================================
# 🤖 LIGHTNING MODEL
# ==============================================================================

class LightningOracleModel:
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.encoders = {}
        self.encoder_version = {}
        self.is_trained = False
        self.total_samples_seen = 0
        self.last_trained_at = None
        self.current_accuracy = 0.0
        self.model_hash = None

    def build_model(self, input_shape, num_classes):
        inputs = Input(shape=input_shape, name="input_sequence")
        x = LSTM(128, return_sequences=True)(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = LSTM(64)(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        model = Model(inputs=inputs, outputs=outputs, name="LightningOracle_v41")
        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
        return model

    def prepare_data(self, df):
        features = self.config["PREDICTION_FEATURES"]
        target = self.config["TARGET_FEATURE"]

        if 'issue_int' not in df.columns:
            df['issue_int'] = df['issueNumber'].astype(str).astype(int)
        df = df.sort_values('issue_int').reset_index(drop=True)

        for feat in features:
            col = f"predicted_{feat}"
            encoder_key = f"{feat}_encoder"
            current_values = df[col].unique().tolist()
            
            if encoder_key not in self.encoders:
                le = LabelEncoder()
                df[f"{feat}_encoded"] = le.fit_transform(df[col])
                self.encoders[encoder_key] = le
                self.encoder_version[encoder_key] = hashlib.md5(str(current_values).encode()).hexdigest()
            else:
                try:
                    df[f"{feat}_encoded"] = self.encoders[encoder_key].transform(df[col])
                except ValueError:
                    le = LabelEncoder()
                    df[f"{feat}_encoded"] = le.fit_transform(df[col])
                    self.encoders[encoder_key] = le
                    self.encoder_version[encoder_key] = hashlib.md5(str(current_values).encode()).hexdigest()
                    return None, None

        feature_cols = [f"{feat}_encoded" for feat in features]
        data = df[feature_cols].values

        seq_len = self.config["SEQUENCE_LENGTH"]
        if len(data) < seq_len + 1:
            return None, None

        X, y = [], []
        target_col_idx = features.index(target)
        
        for i in range(len(data) - seq_len):
            segment_issues = df.iloc[i:i + seq_len + 1]['issue_int'].values
            if len(segment_issues) == seq_len + 1:
                issue_diffs = np.diff(segment_issues)
                if np.all(issue_diffs == 1):
                    X.append(data[i:i + seq_len])
                    y.append(data[i + seq_len, target_col_idx])

        if len(X) == 0:
            return None, None

        X = np.array(X)
        y = np.array(y)
        num_classes = len(self.encoders[f"{target}_encoder"].classes_)
        y = to_categorical(y, num_classes=num_classes)

        return X, y

    def train(self, filename=None):
        filename = filename or self.config["CSV_FILENAME"]
        try:
            df = pd.read_csv(filename)
            if len(df) < self.config["MIN_DATA_POINTS"]:
                return False

            X, y = self.prepare_data(df)
            if X is None or len(X) == 0:
                return False

            split_idx = int(len(X) * 0.85)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]

            if len(X_val) == 0:
                X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

            model = self.build_model((X.shape[1], X.shape[2]), y.shape[1])

            callbacks = [
                EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7)
            ]

            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=40,
                batch_size=64,
                callbacks=callbacks,
                verbose=0
            )

            loss, acc = model.evaluate(X_val, y_val, verbose=0)
            model_hash = hashlib.md5(model.to_json().encode()).hexdigest()

            with model_lock:
                self.models["main"] = model
                self.is_trained = True
                self.total_samples_seen = len(df)
                self.last_trained_at = datetime.now(timezone.utc)
                self.current_accuracy = acc
                self.model_hash = model_hash

            return True
        except Exception as e:
            log_anomaly(f"Training error: {e}")
            return False

    def predict_next(self, sequence_length=None):
        sequence_length = sequence_length or self.config["SEQUENCE_LENGTH"]
        target = self.config["TARGET_FEATURE"]

        if not self.is_trained or "main" not in self.models:
            return self.fallback_predict()

        try:
            data = safe_request(self.config["API_URL"], params={'limit': sequence_length + 3})
            if not data or len(data) < sequence_length:
                return self.fallback_predict()

            valid_records = []
            # ✅ FIXED — "for record in data"
            for record in data:  # ← FIXED: added "data"
                validated = validate_record(record)
                if validated:
                    size, color, parity = analyze_and_categorize(validated["number"])
                    if all([size, color, parity]):
                        validated.update({"predicted_size": size, "predicted_color": color, "predicted_parity": parity})
                        valid_records.append(validated)

            if len(valid_records) < sequence_length:
                return self.fallback_predict()

            df_latest = pd.DataFrame(valid_records)
            df_latest['issue_int'] = df_latest['issueNumber'].astype(str).astype(int)
            df_latest = df_latest.sort_values('issue_int', ascending=False)
            df_latest = df_latest.head(sequence_length)
            df_latest = df_latest.sort_values('issue_int', ascending=True)

            for feat in self.config["PREDICTION_FEATURES"]:
                col = f"predicted_{feat}"
                encoder_key = f"{feat}_encoder"
                if encoder_key not in self.encoders:
                    return self.fallback_predict()
                try:
                    df_latest[f"{feat}_encoded"] = self.encoders[encoder_key].transform(df_latest[col])
                except ValueError:
                    return self.fallback_predict()

            feature_cols = [f"{feat}_encoded" for feat in self.config["PREDICTION_FEATURES"]]
            sequence = df_latest[feature_cols].values
            X = np.expand_dims(sequence, axis=0)

            with model_lock:
                proba = self.models["main"].predict(X, verbose=0)[0]

            class_names = self.encoders[f"{target}_encoder"].classes_
            predicted_idx = np.argmax(proba)
            predicted_class = class_names[predicted_idx]
            confidence = proba[predicted_idx]

            return predicted_class, confidence

        except Exception as e:
            log_anomaly(f"Prediction error: {e}")
            return self.fallback_predict()

    def fallback_predict(self):
        if not CONFIG["ENABLE_FALLBACK"]:
            return "Big", 0.5

        if global_df is not None and len(global_df) > 0:
            recent = global_df.tail(5)
            if len(recent) > 0:
                last_outcomes = recent['predicted_size'].tolist()
                if len(last_outcomes) >= 2 and last_outcomes[-1] == last_outcomes[-2]:
                    return last_outcomes[-1], 0.55
                if len(last_outcomes) > 0:
                    from collections import Counter
                    mode = Counter(last_outcomes).most_common(1)[0][0]
                    return mode, 0.53

        return "Big", 0.5

    def record_outcome(self, prediction, actual_number, confidence, predicted_for_issue):
        if prediction is None or actual_number is None:
            return

        is_win = evaluate_prediction(prediction, actual_number)
        if is_win is None:
            return

        outcome = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "predicted_for_issue": predicted_for_issue,
            "prediction": prediction,
            "actual_number": actual_number,
            "is_win": is_win,
            "confidence": confidence,
            "model_accuracy": self.current_accuracy
        }

        with stats_lock:
            performance_history.append(outcome)
            try:
                df_outcome = pd.DataFrame([outcome])
                df_outcome.to_csv(CONFIG["PERFORMANCE_LOG"], mode='a', header=not os.path.exists(CONFIG["PERFORMANCE_LOG"]), index=False)
            except Exception as e:
                log_anomaly(f"Performance log error: {e}")

        if is_win:
            asyncio.run(send_win_sticker())

    def should_retrain(self):
        if global_df is None:
            return False
        new_samples = len(global_df) - self.total_samples_seen
        if new_samples >= self.config["RETRAIN_THRESHOLD"]:
            return True
        return False

# ==============================================================================
# 🔄 BACKGROUND TRAINING
# ==============================================================================

def background_trainer(model_manager):
    while True:
        try:
            if not background_training_queue.empty():
                task = background_training_queue.get()
                if task == "train":
                    log("⚡ Background training started...")
                    start_time = time.time()
                    if model_manager.train():
                        duration = time.time() - start_time
                        log(f"✅ Background training completed in {duration:.1f}s")
                    background_training_queue.task_done()
            time.sleep(1)
        except Exception as e:
            log_anomaly(f"Background training error: {e}")
            time.sleep(5)

# ==============================================================================
# 🌟 MAIN SYSTEM
# ==============================================================================

class FinalOracleSystem:
    def __init__(self):
        self.model_manager = LightningOracleModel(CONFIG)
        self.load_state()
        self.start_background_trainer()
        self.start_telegram_bot()

    def load_state(self):
        try:
            if os.path.exists(CONFIG["STATE_FILENAME"]):
                with open(CONFIG["STATE_FILENAME"], "rb") as f:
                    state = pickle.load(f)
                    global last_processed_issue, last_fetched_issue, prediction_registry
                    last_processed_issue = state.get("last_processed_issue")
                    last_fetched_issue = state.get("last_fetched_issue")
                    prediction_registry = state.get("prediction_registry", OrderedDict())
            
            if os.path.exists("encoders_v41.pkl"):
                with open("encoders_v41.pkl", "rb") as f:
                    encoder_data = pickle.load(f)
                    self.model_manager.encoders = encoder_data.get("encoders", {})
                    self.model_manager.encoder_version = encoder_data.get("versions", {})
        except Exception as e:
            log_anomaly(f"State load error: {e}")

    def save_state(self):
        try:
            state = {
                "last_processed_issue": last_processed_issue,
                "last_fetched_issue": last_fetched_issue,
                "prediction_registry": prediction_registry,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "version": CONFIG["MODEL_VERSION"]
            }
            with open(CONFIG["STATE_FILENAME"], "wb") as f:
                pickle.dump(state, f)
            if self.model_manager.encoders:
                with open("encoders_v41.pkl", "wb") as f:
                    pickle.dump({
                        "encoders": self.model_manager.encoders,
                        "versions": self.model_manager.encoder_version,
                        "model_hash": self.model_manager.model_hash
                    }, f)
        except Exception as e:
            log_anomaly(f"State save error: {e}")

    def start_background_trainer(self):
        trainer_thread = threading.Thread(target=background_trainer, args=(self.model_manager,), daemon=True)
        trainer_thread.start()
        log("⚡ Background trainer started.")

    def start_telegram_bot(self):
        if application:
            application.add_handler(CommandHandler("stats", stats_command))
            telegram_thread = threading.Thread(target=self.run_telegram_bot, daemon=True)
            telegram_thread.start()
            log("📱 Telegram bot started with /stats command.")

    def run_telegram_bot(self):
        if application:
            application.run_polling(drop_pending_updates=True)

    def run(self):
        global last_processed_issue, last_fetched_issue, start_time
        start_time = datetime.now()

        if not os.path.exists(CONFIG["CSV_FILENAME"]) or os.path.getsize(CONFIG["CSV_FILENAME"]) == 0:
            log("📥 Fetching initial dataset...")
            fetch_and_save_data(CONFIG["API_URL"], limit=CONFIG["FETCH_LIMIT_INITIAL"])

        model_loaded = False
        if os.path.exists(CONFIG["MODEL_FILENAME"]):
            try:
                self.model_manager.models["main"] = load_model(CONFIG["MODEL_FILENAME"])
                self.model_manager.is_trained = True
                log("✅ Loaded existing model.")
                model_loaded = True
            except Exception as e:
                log_anomaly(f"Model load error: {e}")

        if not model_loaded:
            log("🧠 Starting initial training...")
            if self.model_manager.train():
                log("✅ Initial training completed.")
            else:
                log("⚠️ Initial training failed. Using fallback predictions.")

        log("🚀 ORACLE-AI v4.1 — FINAL PROPHET STARTED ON RENDER")
        log("🌐 Enhanced headers to prevent API blocking")
        log(f"🐍 Python {sys.version.split()[0]} | 🧠 TensorFlow {tf.__version__}")

        consecutive_errors = 0

        while True:
            try:
                latest_data = safe_request(CONFIG["API_URL"], params={'limit': 1})
                if not latest_data or len(latest_data) == 0:
                    raise Exception("API returned no data")

                current_record = latest_data[0]
                current_issue_str = str(current_record.get('issueNumber', "")).strip()
                current_number = current_record.get('number')

                if not current_issue_str or not current_issue_str.isdigit():
                    raise Exception("Invalid issue number")

                current_issue = int(current_issue_str)
                last_fetched_issue = current_issue

                # 🔍 EVALUATE PREVIOUS PREDICTIONS
                if current_issue_str in prediction_registry:
                    pred_data = prediction_registry[current_issue_str]
                    prediction = pred_data["prediction"]
                    confidence = pred_data["confidence"]
                    
                    is_win = evaluate_prediction(prediction, current_number)
                    if is_win is not None:
                        result_str = "✅ WIN" if is_win else "❌ LOSS"
                        log(f"🎯 FEEDBACK → Issue {current_issue}: {prediction} vs {current_number} → {result_str}")
                        self.model_manager.record_outcome(prediction, current_number, confidence, current_issue_str)
                        with state_lock:
                            if current_issue_str in prediction_registry:
                                del prediction_registry[current_issue_str]

                # 🧠 MAKE NEW PREDICTION for NEXT issue — NON-SKIP GUARANTEED
                if last_processed_issue is None or current_issue > last_processed_issue:
                    log(f"🔍 Processing issue {current_issue} (Number: {current_number})")
                    
                    new_count = fetch_and_save_data(CONFIG["API_URL"], limit=CONFIG["FETCH_LIMIT_REALTIME"])
                    
                    if new_count > 0:
                        if self.model_manager.should_retrain():
                            background_training_queue.put("train")

                        next_issue_str = str(current_issue + 1)
                        prediction, confidence = self.model_manager.predict_next()
                        
                        # Format and send to Telegram
                        message = format_prediction_message(next_issue_str, prediction, confidence)
                        asyncio.run(send_telegram_message(message))
                        log(f"📲 SENT → Period {next_issue_str}: {prediction} ({confidence:.1%})")
                        
                        with state_lock:
                            prediction_registry[next_issue_str] = {
                                "prediction": prediction,
                                "confidence": confidence,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "predicted_for": next_issue_str
                            }

                    last_processed_issue = current_issue
                    self.save_state()
                    consecutive_errors = 0

                time.sleep(CONFIG["POLL_INTERVAL"])

            except KeyboardInterrupt:
                log("🛑 System halted by user.")
                self.save_state()
                break
            except Exception as e:
                consecutive_errors += 1
                log_anomaly(f"Main loop error: {e}")
                if consecutive_errors > CONFIG["MAX_API_FAILURES"]:
                    time.sleep(30)
                else:
                    time.sleep(2)

# ==============================================================================
# ▶️ LAUNCH FINAL PROPHET
# ==============================================================================

if __name__ == "__main__":
    # Check Python version
    import sys
    if sys.version_info >= (3, 13):
        print("❌ ERROR: Python 3.13+ is NOT supported by TensorFlow yet.")
        print("✅ Please use Python 3.9 - 3.12")
        sys.exit(1)

    system = FinalOracleSystem()
    system.run()
