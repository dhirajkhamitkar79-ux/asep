"""
Sepsis Early Warning System — Flask Backend
Multimodal Deep Learning for Sepsis Prediction in ICUs
"""

import os
import json
import random
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

# ─── App Setup ───────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# ─── Global State ────────────────────────────────────────────────────────────

model = None
scaler = None
feature_columns = None  # columns after one-hot encoding (minus sepsis_label)
raw_df = None           # original dataframe
dataset_stats = {}
model_metrics = {}
training_history = {}

# ─── Categorical column definitions ─────────────────────────────────────────

CATEGORICAL_COLS = ['gender', 'ethnicity', 'insurance', 'hospital_admit_source']

# Possible values (from the dataset)
CATEGORICAL_VALUES = {
    'gender': ['F', 'M'],
    'ethnicity': ['Asian', 'Black', 'Hispanic', 'Other', 'White'],
    'insurance': ['Medicaid', 'Medicare', 'Private', 'Self-Pay'],
    'hospital_admit_source': ['Direct', 'ED', 'Floor', 'OR', 'Transfer']
}

# ─── Initialize: Load Data, Train Model ──────────────────────────────────────

def initialize():
    global model, scaler, feature_columns, raw_df, dataset_stats, model_metrics, training_history

    print("🔄 Loading dataset...")
    csv_path = os.path.join(os.path.dirname(__file__), 'sepsis_icu_synthetic.csv')
    raw_df = pd.read_csv(csv_path)

    # Compute dataset statistics from raw data
    dataset_stats = compute_stats(raw_df)

    # Preprocessing (replicate notebook)
    df = raw_df.copy()
    df = df.drop(['subject_id'], axis=1)
    df = df.fillna(df.mean(numeric_only=True))
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop('sepsis_label', axis=1)
    y = df['sepsis_label']

    feature_columns = list(X.columns)

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Build & train model
    print("🧠 Training deep learning model...")
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype("int32").flatten()
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    model_metrics = {
        'test_accuracy': float(acc),
        'test_loss': float(loss),
        'classification_report': report,
        'confusion_matrix': cm,
        'architecture': [
            {'layer': 'Dense', 'units': 128, 'activation': 'relu'},
            {'layer': 'Dropout', 'rate': 0.3},
            {'layer': 'Dense', 'units': 64, 'activation': 'relu'},
            {'layer': 'Dropout', 'rate': 0.3},
            {'layer': 'Dense', 'units': 1, 'activation': 'sigmoid'},
        ],
        'optimizer': 'Adam',
        'loss_function': 'Binary Crossentropy',
        'epochs': 20,
        'batch_size': 32,
        'total_features': X_train.shape[1],
        'train_samples': X_train.shape[0],
        'test_samples': X_test.shape[0],
    }

    training_history = {
        'accuracy': [float(v) for v in history.history['accuracy']],
        'val_accuracy': [float(v) for v in history.history['val_accuracy']],
        'loss': [float(v) for v in history.history['loss']],
        'val_loss': [float(v) for v in history.history['val_loss']],
    }

    print(f"✅ Model trained — Test Accuracy: {acc:.4f}")


def compute_stats(df):
    """Compute dashboard statistics from raw dataframe."""
    total = len(df)
    sepsis_count = int(df['sepsis_label'].sum())
    sepsis_rate = round(sepsis_count / total * 100, 1)
    avg_age = round(float(df['age'].mean()), 1)
    avg_sofa = round(float(df['sofa_score'].mean()), 1)
    avg_hr = round(float(df['hr_mean'].mean()), 1)
    avg_temp = round(float(df['temp_celsius_mean'].mean()), 1)
    avg_spo2 = round(float(df['spo2_mean'].mean()), 1)
    avg_rr = round(float(df['respiratory_rate_mean'].mean()), 1)
    avg_sbp = round(float(df['sbp_mean'].mean()), 1)
    gender_dist = df['gender'].value_counts().to_dict()
    age_groups = {
        '18-40': int(((df['age'] >= 18) & (df['age'] < 40)).sum()),
        '40-60': int(((df['age'] >= 40) & (df['age'] < 60)).sum()),
        '60-80': int(((df['age'] >= 60) & (df['age'] < 80)).sum()),
        '80+': int((df['age'] >= 80).sum()),
    }
    return {
        'total_patients': total,
        'sepsis_count': sepsis_count,
        'sepsis_rate': sepsis_rate,
        'avg_age': avg_age,
        'avg_sofa': avg_sofa,
        'avg_heart_rate': avg_hr,
        'avg_temperature': avg_temp,
        'avg_spo2': avg_spo2,
        'avg_respiratory_rate': avg_rr,
        'avg_sbp': avg_sbp,
        'gender_distribution': gender_dist,
        'age_groups': age_groups,
    }


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')


@app.route('/style.css')
def serve_css():
    return send_from_directory('.', 'style.css')


@app.route('/app.js')
def serve_js():
    return send_from_directory('.', 'app.js')


@app.route('/api/stats')
def api_stats():
    return jsonify(dataset_stats)


@app.route('/api/model-info')
def api_model_info():
    return jsonify({**model_metrics, 'training_history': training_history})


@app.route('/api/sample')
def api_sample():
    """Return a random patient's raw feature values."""
    idx = random.randint(0, len(raw_df) - 1)
    row = raw_df.iloc[idx].to_dict()
    # Convert NaN to None for JSON
    for k, v in row.items():
        if pd.isna(v):
            row[k] = None
        elif isinstance(v, (np.int64, np.int32)):
            row[k] = int(v)
        elif isinstance(v, (np.float64, np.float32)):
            row[k] = float(v)
    return jsonify(row)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Accepts raw patient features as JSON. Preprocesses them identically
    to training and returns prediction.
    """
    data = request.json

    try:
        # Build a single-row dataframe matching the raw CSV format (without subject_id, sepsis_label)
        row = {}

        # Numeric columns from the training data (all columns minus subject_id, categoricals, and sepsis_label)
        all_cols = list(raw_df.columns)
        for col in all_cols:
            if col in ['subject_id', 'sepsis_label']:
                continue
            if col in CATEGORICAL_COLS:
                row[col] = data.get(col, '')
            else:
                val = data.get(col)
                if val is None or val == '' or val == 'null':
                    # Use dataset mean for missing
                    row[col] = float(raw_df[col].mean())
                else:
                    row[col] = float(val)

        # Create dataframe
        single_df = pd.DataFrame([row])

        # One-hot encode
        single_df = pd.get_dummies(single_df, drop_first=True)

        # Ensure all feature columns exist (add missing ones as 0)
        for col in feature_columns:
            if col not in single_df.columns:
                single_df[col] = 0

        # Reorder to match training
        single_df = single_df[feature_columns]

        # Scale
        X_input = scaler.transform(single_df.values)

        # Predict
        prob = float(model.predict(X_input, verbose=0)[0][0])

        # Determine risk level
        if prob < 0.2:
            risk = 'Low'
            color = '#00e676'
        elif prob < 0.5:
            risk = 'Moderate'
            color = '#ffab00'
        elif prob < 0.75:
            risk = 'High'
            color = '#ff6d00'
        else:
            risk = 'Critical'
            color = '#ff1744'

        # Compute feature importances (approximate via absolute scaled input values)
        scaled_vals = X_input[0]
        abs_vals = np.abs(scaled_vals)
        top_indices = np.argsort(abs_vals)[::-1][:8]

        contributing_factors = []
        for i in top_indices:
            col_name = feature_columns[i]
            contributing_factors.append({
                'feature': col_name,
                'importance': float(abs_vals[i]),
                'value': float(scaled_vals[i]),
                'raw_value': float(single_df.iloc[0][col_name]) if col_name in single_df.columns else 0
            })

        return jsonify({
            'sepsis_probability': round(prob, 4),
            'risk_level': risk,
            'risk_color': color,
            'contributing_factors': contributing_factors,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    initialize()
    print("🚀 Server starting at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
