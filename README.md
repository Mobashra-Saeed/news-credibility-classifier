# News Credibility Classification Engine

This undergraduate thesis project investigates binary classification of news text with the ISOT Fake and Real News dataset. It assigns each article body to either `Fake News` or `Not A Fake News` using a TF-IDF representation and a Gradient Boosting Classifier (GBC). The repository contains the reproducible notebook used for data preparation and model comparison, serialized inference artifacts, a Flask prediction API, and a static browser interface deployed through Vercel.

**Live Demo:** [news-credibility-classifier.vercel.app](https://news-credibility-classifier.vercel.app/)

The deployed model receives article text only. Article metadata is excluded from training and inference: the notebook removes `title`, `subject`, and `date` before TF-IDF fitting, preventing publication source, category, or date cues from becoming available as direct features. The system is designed for the ISOT classification setting and should be interpreted as a text-style classification study rather than a general fact-checking or source-verification service.

## System Overview

The repository separates model development from runtime inference:

1. `Fake.csv` and `True.csv` are loaded and assigned binary labels (`0` for fake, `1` for true).
2. The notebook removes the final 10 rows from each source file for manual testing, concatenates the remaining records, removes `title`, `subject`, and `date`, shuffles the rows, and creates a 75/25 train/test split.
3. A `TfidfVectorizer` is fitted on training text and transforms the held-out test text. The serialized vectorizer has a 95,396-term vocabulary.
4. Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting classifiers are trained and evaluated. The serialized GBC is the runtime model.
5. The Flask endpoint loads both serialized artifacts, cleans submitted text, transforms it, predicts a class, and returns JSON.
6. The static interface sends the text to `/api/predict` and displays the label and model-provided class probability.

### Training and evaluation

```mermaid
flowchart TD
    A[ISOT CSVs: Fake.csv and True.csv] --> B[Assign labels: 0 fake, 1 real]
    B --> C[Remove title, subject, and date]
    C --> D[Clean article text]
    D --> E[Shuffle and split 75% / 25%]
    E --> F[Fit TF-IDF on training text]
    F --> G[Train GBC and comparison models]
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

| Split file | Rows | Columns | Missing values |
|---|---:|---|---:|
| `Fake.csv` | 23,481 | `title`, `text`, `subject`, `date` | 0 |
| `True.csv` | 21,417 | `title`, `text`, `subject`, `date` | 0 |

The model does not use `title`, `subject`, or `date`. The notebook's manual-test partitions also remove only the final 10 rows from each data frame. Remaining content is shuffled before splitting; the class labels are derived entirely from the source CSV partition (`Fake.csv = 0`, `True.csv = 1`).

The notebook and API apply the same text-cleaning steps: lowercase conversion, bracket and URL removal, non-word and punctuation removal, HTML-tag and newline normalization, and removal of tokens containing digits.

## Text Representation and Model

`TfidfVectorizer` converts each cleaned article body into a sparse term-frequency/inverse-document-frequency matrix. Default scikit-learn vectorizer settings are used in the notebook; no n-gram range or explicit stop-word list is configured. The fitted vectorizer contains 95,396 vocabulary features.

The evaluated `GradientBoostingClassifier` is serialized through Joblib as `gbc_model.pkl`. When trained in the notebook, Logistic Regression is also saved as `lr_model.pkl`. The API loads the model pickles found in the repository root and defaults to GBC when available.

The API reports the selected classifier's predicted-class probability, rounded to one decimal place. This probability describes model alignment with ISOT text patterns, not factual truth.

## Evaluation

The notebook reserves 25% of the prepared data for testing with `random_state=42`. Its final evaluation cell writes the active model name and `classification_report(y_test, y_pred, output_dict=True)` to `metrics.json`. `GET /api/metrics` serves that saved report for the UI's held-out ISOT test-set metrics table; prediction requests do not compute evaluation metrics.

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

`GET /api/metrics?model=gbc` returns the saved `classification_report` for the requested model. Use `lr` to retrieve Logistic Regression metrics. Per-model reports are selected when available; a legacy single-report file is returned only for the model it identifies. The endpoint returns `404` with a JSON error if the requested model's metrics or the metrics file has not been generated.

The API uses these HTTP outcomes:

- `200`: a non-empty text value was transformed and classified.
- `400`: the request JSON, model key, or `text` value is invalid.
- `404`: a requested model is not available, or evaluation metrics have not been generated.
- `500`: model prediction or metrics loading failed; the API returns a JSON error.

The browser labels probabilities and held-out metrics as ISOT text-pattern classification results. They are not factual truth scores or independent verification of claims.

## Repository Structure

| Path | Purpose |
|---|---|
| `news-credibility.ipynb` | Data loading, metadata removal, preprocessing, train/test split, model comparison, artifact export, and inference examples. |
| `Fake.csv` | ISOT fake-news partition with 23,481 rows. |
| `True.csv` | ISOT true-news partition with 21,417 rows. |
| `tfidf_vectorizer.pkl` | Fitted 95,396-feature TF-IDF vectorizer. |
| `gbc_model.pkl` | Serialized Gradient Boosting classifier used as the primary model when available. |
| `lr_model.pkl` | Optional serialized Logistic Regression classifier for model selection. |
| `metrics.json` | Held-out test-set `classification_report` for the active evaluated model, generated by the notebook. |
| `api/index.py` | Flask app, `/api/predict`, and `/api/metrics` endpoints. |
| `public/index.html` | Interface with sample articles, predictions, and a dynamic held-out metrics table. |
| `vercel.json` | Vercel Python/static build and route configuration. |
| `requirements.txt` | Flask, scikit-learn, and Joblib runtime dependencies. |
| `run_project.bat` | Existing Windows helper that activates `.venv` and opens Jupyter Notebook. |

## Local Setup

The project has no required API key or environment variable. It uses only the locally serialized vectorizer and classifier. It does not call an external model API, and no network fallback is implemented.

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
