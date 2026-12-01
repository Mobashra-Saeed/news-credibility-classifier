# News Credibility Classification Engine

This project demonstrates binary classification of submitted news text with the ISOT Fake and Real News dataset. It assigns text to either `Fake News` or `Not A Fake News` using TF-IDF with a selectable Gradient Boosting Classifier (GBC) or Logistic Regression model. The repository contains a notebook for data preparation and model comparison, serialized inference artifacts, a Flask prediction API, and a static browser interface configured for Vercel deployment.

**Live Demo:** [news-credibility-classifier.vercel.app](https://news-credibility-classifier.vercel.app/)

The model receives the submitted text only. Article metadata is excluded from training: the notebook removes `title`, `subject`, and `date` before TF-IDF fitting, so those fields are not direct model features. The system is designed for the ISOT classification setting and should be interpreted as a text-style classification study rather than a general fact-checking or source-verification service.

## System Overview

The repository separates model development from runtime inference:

1. `Fake.csv` and `True.csv` are loaded and assigned binary labels (`0` for fake, `1` for true).
2. The notebook drops rows with missing or blank text, removes duplicate text within each source file, strips Reuters datelines and mentions, and deduplicates again. It concatenates the records, removes `title`, `subject`, and `date`, then creates a stratified 75/25 train/test split with `random_state=42`.
3. A `TfidfVectorizer` is fitted on training text and transforms the held-out test text. The checked-in vectorizer has a 92,840-term vocabulary.
4. Logistic Regression and Gradient Boosting classifiers are trained and evaluated. Both serialized models can be selected by the API; GBC is the default when available.
5. The Flask endpoint loads the serialized vectorizer and available model pickles, cleans submitted text, transforms it, predicts a class, and returns JSON.
6. The static interface sends the text to `/api/predict` and displays the label and model-provided class probability.

### Training and evaluation

```mermaid
flowchart TD
    A[ISOT CSVs: Fake.csv and True.csv] --> B[Assign labels: 0 fake, 1 real]
    B --> C[Filter blank text, deduplicate, clean Reuters datelines]
    C --> D[Remove title, subject, and date]
    D --> E[Normalize text and stratified 75% / 25% split]
    E --> F[Fit TF-IDF on training text]
    F --> G[Train Logistic Regression and GBC]
    G --> H[Evaluate held-out test set]
    H --> I[Export model pickles and metrics.json]
```

### Browser inference

```mermaid
flowchart TD
    A[Browser: public/index.html] -->|POST text as JSON| B[Flask: api/index.py]
    C[Serialized TF-IDF vectorizer] --> B
    D[Selected LR or GBC model] --> B
    B --> E[Clean and transform text]
    E --> F[Predict and calculate class probability]
    F --> G[Return prediction and confidence]
    G -->|JSON response| A
    A -->|GET /api/metrics| B
```

## Data and Leakage Controls

The repository contains both ISOT CSV partitions:

| File | Raw rows | Blank `text` rows | Rows after notebook cleaning | Columns |
|---|---:|---:|---:|---|
| `Fake.csv` | 23,481 | 630 | 17,449 | `title`, `text`, `subject`, `date` |
| `True.csv` | 21,417 | 1 | 21,189 | `title`, `text`, `subject`, `date` |

The CSVs contain no null values in these columns, but the notebook also removes blank text rows. It removes duplicate `text` values separately within each source file, strips Reuters datelines and mentions, and deduplicates again before combining the data. The class labels are derived entirely from the source CSV (`Fake.csv = 0`, `True.csv = 1`). The notebook removes `title`, `subject`, and `date`, then uses a stratified random split; it does not reserve a separate manual-test partition or use a time-based split.

The notebook and API apply the same text normalization to model input: lowercase conversion, bracket and URL removal, non-word and punctuation removal, HTML-tag and newline normalization, and removal of tokens containing digits. The notebook additionally performs the dataset-specific Reuters cleanup described above before splitting.

## Text Representation and Model

`TfidfVectorizer` converts each cleaned text input into a sparse term-frequency/inverse-document-frequency matrix. Default scikit-learn vectorizer settings are used in the notebook; no n-gram range or explicit stop-word list is configured. The checked-in fitted vectorizer contains 92,840 vocabulary features.

The notebook serializes both the evaluated `GradientBoostingClassifier` as `gbc_model.pkl` and Logistic Regression as `lr_model.pkl` through Joblib. The API loads available model pickles from the repository root and defaults to GBC when available, otherwise LR.

The API reports the selected classifier's predicted-class probability, rounded to one decimal place. This probability describes model alignment with ISOT text patterns, not factual truth.

## Evaluation

The notebook reserves 25% of the prepared data for a stratified test set with `random_state=42`. Its final evaluation cell writes classification reports for both models, along with model names and the default model, to `metrics.json`. `GET /api/metrics` serves the saved report for the selected model to the UI; prediction requests do not compute evaluation metrics.

## API Behavior

### Endpoint

`POST /api/predict`

Request:

```json
{
  "text": "Article body or headline text",
  "model": "gbc"
}
```

The `model` field is optional. Supported values are `gbc` and `lr`; when omitted, the API uses GBC when available, otherwise LR. LR inference is available after the notebook has saved `lr_model.pkl`.

Successful response:

```json
{
  "prediction": "Not A Fake News",
  "confidence": 99.1,
  "model": "gbc",
  "status": "success"
}
```

`GET /api/metrics?model=gbc` returns the saved `classification_report` for the requested model. Use `lr` to retrieve Logistic Regression metrics. Per-model reports are selected when available; a legacy single-report file is associated with its recorded model, or with the API's default model if the file does not identify one. The endpoint returns `404` with a JSON error if the requested model's metrics or the metrics file has not been generated.

The API uses these HTTP outcomes:

- `200`: a non-empty text value was transformed and classified.
- `400`: the request JSON, model key, or `text` value is invalid.
- `404`: a requested model is not available, or evaluation metrics have not been generated.
- `500`: model prediction or metrics loading failed; the API returns a JSON error.

The browser labels probabilities and held-out metrics as ISOT text-pattern classification results. They are not factual truth scores or independent verification of claims.

## Repository Structure

| Path | Purpose |
|---|---|
| `news-credibility.ipynb` | Data filtering and cleaning, metadata removal, stratified train/test split, Logistic Regression and GBC comparison, artifact export, and inference examples. |
| `Fake.csv` | ISOT fake-news partition with 23,481 rows. |
| `True.csv` | ISOT true-news partition with 21,417 rows. |
| `tfidf_vectorizer.pkl` | Fitted 92,840-feature TF-IDF vectorizer. |
| `gbc_model.pkl` | Serialized Gradient Boosting classifier used as the primary model when available. |
| `lr_model.pkl` | Optional serialized Logistic Regression classifier for model selection. |
| `metrics.json` | Held-out test-set classification reports for Logistic Regression and GBC, generated by the notebook. |
| `api/index.py` | Flask app, `/api/predict`, and `/api/metrics` endpoints. |
| `public/index.html` | Interface with sample articles, predictions, and a dynamic held-out metrics table. |
| `vercel.json` | Vercel Python/static build and route configuration. |
| `requirements.txt` | Flask, scikit-learn, and Joblib runtime dependencies. |
| `run_project.bat` | Existing Windows helper that activates `.venv` and opens Jupyter Notebook. |

## Local Setup

The prediction API has no required API key or environment variable. Inference uses the locally serialized vectorizer and classifier; the API does not call an external model API or implement a network fallback.

### Windows PowerShell

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the local app (Flask serves both the browser interface and prediction API):

```powershell
python -m flask --app api/index.py run --port 5000
```

Open `http://127.0.0.1:5000/` in your browser. Keep this terminal open while using the app.

Test the endpoint in a second PowerShell window:

```powershell
$body = @{ text = "WASHINGTON (Reuters) - The Senate passed legislation today." } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body $body
```

To select an available model explicitly, include `"model": "lr"` or `"model": "gbc"` in the JSON body. If omitted, the API defaults to GBC when available.

Open the notebook from the repository root:

```powershell
python -m pip install jupyter
python -m jupyter notebook news-credibility.ipynb
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m flask --app api/index.py run --port 5000
```

Open `http://127.0.0.1:5000/` in your browser.

Test in a second terminal:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"WASHINGTON (Reuters) - The Senate passed legislation today."}'
python -m pip install jupyter
python -m jupyter notebook news-credibility.ipynb
```

### Static interface

For local use, serve the interface and API together with the Flask command above. The page posts to the same-origin `/api/predict` route; a separate static server such as `python -m http.server` will not proxy API requests.

Run the notebook cells from top to bottom to export the vectorizer, available classifier pickles, and `metrics.json`. The final evaluation cell trains and saves GBC and writes its held-out classification report.

There is no automated unit-test suite or test command in the repository. Validation currently consists of the executed notebook's held-out classification reports and manual `curl` or PowerShell requests against `/api/predict`.

## Vercel Deployment

`vercel.json` routes:

- `/api/predict` to `api/index.py` using `@vercel/python`.
- `/api/metrics` to `api/index.py` using `@vercel/python`.
- Other routes to files under `public/` using `@vercel/static`.

After installing the Vercel CLI and authenticating, deploy from the repository root:

```bash
npm install -g vercel
vercel
vercel --prod
```

Vercel deploys the same local pickle artifacts. The runtime therefore needs the serialized files at the repository root and the dependencies listed in `requirements.txt`.

## Scope and Limitations

- Predictions are based on the wording and style of ISOT article text; they are not evidence of factual correctness.
- The class distributions and vocabulary reflect the supplied dataset and may not transfer to current news, other languages, satire, opinion, or domains outside the training corpus.
- The notebook removes source metadata, but document duplicates, shared boilerplate, or temporal and editorial patterns may still encode dataset-specific structure not visible as explicit `title`, `subject`, or `date` features.
- No automated tests, calibration analysis, confusion matrix export, or cross-validation procedure is included in the repository.
- `predict_proba` is returned as a confidence score, but this is model class probability, not an external estimate of factual truth or confidence in real-world news verification.
