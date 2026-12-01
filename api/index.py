import json
import os
import re
import string

import joblib
from flask import Flask, jsonify, request

base_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(base_dir, '..'))
public_dir = os.path.join(root_dir, 'public')

app = Flask(__name__, static_folder=public_dir, static_url_path="")

vectorizer_path = os.path.join(root_dir, "tfidf_vectorizer.pkl")
metrics_path = os.path.join(root_dir, "metrics.json")
model_paths = {
    "lr": os.path.join(root_dir, "lr_model.pkl"),
    "gbc": os.path.join(root_dir, "gbc_model.pkl"),
}
model_names = {
    "lr": "Logistic Regression",
    "gbc": "Gradient Boosting Classifier",
}
model_name_aliases = {
    "lr": "lr",
    "logistic regression": "lr",
    "logisticregression": "lr",
    "gbc": "gbc",
    "gradient boosting classifier": "gbc",
    "gradientboostingclassifier": "gbc",
}

vectorizer = joblib.load(vectorizer_path)
models = {
    name: joblib.load(path)
    for name, path in model_paths.items()
    if os.path.isfile(path)
}
if not models:
    raise FileNotFoundError("No supported model pickle was found in the project root.")

primary_model = "gbc" if "gbc" in models else "lr"


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>+', ' ', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


def error_response(message, status_code):
    return jsonify({
        'prediction': None,
        'confidence': None,
        'status': 'error',
        'error': message
    }), status_code


def normalize_model_name(value):
    if not isinstance(value, str):
        return None
    return model_name_aliases.get(value.strip().lower())


@app.route('/', methods=['GET'])
def home():
    return app.send_static_file('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error_response('Request body must be a JSON object.', 400)

    model_name = data.get("model", primary_model)
    if not isinstance(model_name, str) or model_name.strip().lower() not in model_paths:
        return error_response("Model must be either 'lr' or 'gbc'.", 400)
    model_name = model_name.strip().lower()
    if model_name not in models:
        return error_response(f"The '{model_name}' model is not available.", 404)

    raw_text = data.get('text')
    if not isinstance(raw_text, str) or not raw_text.strip():
        return error_response('Please provide text to evaluate.', 400)

    try:
        cleaned = clean_text(raw_text)
        vectorized = vectorizer.transform([cleaned])
        model = models[model_name]
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = round(float(max(probabilities)) * 100, 1)

        result = "Not A Fake News" if prediction == 1 else "Fake News"
        return jsonify({
            'prediction': result,
            'confidence': confidence,
            'model': model_name,
            'status': 'success'
        })
    except Exception:
        app.logger.exception('Prediction request failed')
        return error_response('The prediction request could not be completed.', 500)


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    requested_model = normalize_model_name(request.args.get("model", primary_model))
    if requested_model is None:
        return jsonify({
            "status": "error",
            "error": "Model must be either 'lr' or 'gbc'."
        }), 400
    if requested_model not in models:
        return jsonify({
            "status": "error",
            "error": f"The '{requested_model}' model is not available."
        }), 404
    if not os.path.isfile(metrics_path):
        return jsonify({
            "status": "error",
            "error": "Evaluation metrics have not been generated. Run the notebook evaluation cell."
        }), 404

    try:
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        if not isinstance(metrics, dict):
            raise ValueError("The evaluation metrics file must contain a JSON object.")

        per_model_metrics = metrics.get("models")
        if isinstance(per_model_metrics, dict):
            selected_metrics = next(
                (
                    value
                    for key, value in per_model_metrics.items()
                    if normalize_model_name(key) == requested_model
                ),
                None,
            )
            if isinstance(selected_metrics, dict):
                report = selected_metrics.get(
                    "report", selected_metrics.get("classification_report")
                )
                if not isinstance(report, dict):
                    raise ValueError(
                        f"The '{requested_model}' classification report is invalid."
                    )
                return jsonify({
                    "model": requested_model,
                    "active_model": selected_metrics.get(
                        "name", model_names[requested_model]
                    ),
                    "classification_report": report,
                })

        report = metrics.get("classification_report", metrics.get("report"))
        if isinstance(report, dict):
            saved_model = (
                metrics.get("model_key")
                or metrics.get("active_model")
                or metrics.get("model")
                or metrics.get("default_model")
                or primary_model
            )
            if normalize_model_name(saved_model) == requested_model:
                return jsonify({
                    "model": requested_model,
                    "active_model": metrics.get(
                        "active_model", model_names[requested_model]
                    ),
                    "classification_report": report,
                })
            return jsonify({
                "status": "error",
                "error": (
                    f"Evaluation metrics for '{requested_model}' have not been "
                    "generated."
                )
            }), 404

        raise ValueError("The evaluation metrics file has an invalid format.")
    except (OSError, json.JSONDecodeError, ValueError):
        app.logger.exception("Could not read evaluation metrics")
        return jsonify({
            "status": "error",
            "error": "The evaluation metrics file could not be read."
        }), 500
