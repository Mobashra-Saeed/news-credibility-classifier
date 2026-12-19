# News Credibility Classification Engine

A CPU-friendly machine-learning portfolio project that studies text-pattern
classification with the ISOT and FA-KES datasets.

The project is an experimental classification demonstration. It does **not**
verify factual truth and is not suitable for reliable real-world fact-checking.

## Project overview

The original application uses TF-IDF and two exploratory classifiers:

- Gradient Boosting
- Logistic Regression

The improved `research_v2` pipeline adds a frozen LinearSVC pipeline and
improved leakage controls. The current local integration makes
`research_svc` the default model while preserving GBC and LR as selectable
original exploratory models.

## Current local integration

- Flask API: `api/index.py`
- Browser interface: `public/index.html`
- Research normalization: `api/research_normalization.py`
- Research metrics: `api/research_metrics.json`
- Frozen research pipeline: `api/research_svc.joblib`
- Original GBC/LR artifacts remain unchanged

The live Vercel deployment status is not claimed here. Local API and frontend
behavior has been verified, but no live deployment was performed.

## Improved methodology

`research_v2` adds:

- deterministic article IDs;
- exact normalized duplicate removal;
- conflicting-label duplicate exclusion;
- five-word shingle near-duplicate detection;
- deterministic connected-component grouping;
- group-aware 70%/15%/15% train/validation/test splitting;
- train-only TF-IDF fitting inside scikit-learn pipelines;
- validation-only model selection;
- one reserved ISOT test evaluation;
- one frozen-model FA-KES external evaluation;
- feature-weight and vocabulary-coverage error analysis.

Only `normalized_text` is eligible as a predictive feature.

## Datasets

- [ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- [FA-KES on Zenodo](https://zenodo.org/records/2607278)

ISOT labels are derived from the fake/real source partitions. FA-KES labels
mean fake versus credible. The label definitions are not identical.

## Verified results

### Original exploratory ISOT split

The original GBC/LR metrics are exploratory single-split results:

- GBC accuracy: 97.805383%
- LR accuracy: 97.712215%

The original test set was used for model selection and has duplicate-leakage
risk. These figures are not directly comparable to the improved evaluation.

### Improved reserved ISOT test

The selected frozen LinearSVC pipeline achieved:

- Accuracy: 98.62536975813468%
- Macro F1: 0.9861247605634689
- Weighted F1: 0.9862478791238612
- Confusion matrix: `[[2557, 52], [27, 3111]]`

### FA-KES external evaluation

The same frozen pipeline achieved:

- Accuracy: 52.52918287937743%
- Balanced accuracy: 0.49971295033027596
- Macro F1: 0.40471107435784925
- Weighted F1: 0.4210433379269803
- Fake-class recall: 0.08011049723756906
- Confusion matrix: `[[29, 333], [33, 376]]`

The fixed ISOT-training majority baseline achieved 53.04798962386511%
FA-KES accuracy. The external result demonstrates poor cross-domain
generalization and does not support factual-verification claims.

## Architecture

```text
Browser
  -> public/index.html
  -> Flask api/index.py
     -> original GBC/LR artifacts
     -> frozen research_svc.joblib
     -> research normalization and metrics
```

The research pipeline is separate from the original deployment artifacts.

## Technologies

- Python 3.14
- Flask 3.1.3
- pandas 3.0.6
- NumPy 2.5.3
- scikit-learn 1.9.1
- Joblib 1.6.0
- pytest 9.0.2
- Vercel Python/static routing

## Local setup

Windows PowerShell from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r research_v2\requirements.txt
```

Start the application:

```powershell
python -m flask --app api/index.py run --port 5000
```

Open `http://127.0.0.1:5000/`.

Run tests:

```powershell
python -m pytest research_v2\tests tests\test_deployment_api.py -q
```

Latest verified test run: **39 passed**.

## Research execution order

```powershell
python research_v2\prepare_dataset.py
python research_v2\near_duplicate_detection.py
python research_v2\split_dataset.py
python research_v2\train_models.py
python research_v2\evaluate_test.py
python research_v2\prepare_external_dataset.py
python research_v2\evaluate_external.py
python research_v2\error_analysis.py
```

These scripts are research evidence. They are not required by the deployed
application.

## Repository structure

```text
api/
  index.py
  research_normalization.py
  research_metrics.json
  research_svc.joblib
public/
  index.html
research_v2/
  README.md
  RESEARCH_REPORT.md
  source scripts
  tests/
  output/
  external_data/
tests/
  test_deployment_api.py
Fake.csv / True.csv
gbc_model.pkl / lr_model.pkl / tfidf_vectorizer.pkl
metrics.json
requirements.txt
vercel.json
```

The raw ISOT datasets are preserved for reproducibility. Research output
datasets are not required by the deployed application.

## Limitations

- The model classifies text patterns, not factual correctness.
- LinearSVC decision scores are not probabilities.
- The 98.63% ISOT result is within-corpus.
- The 52.53% FA-KES result demonstrates poor cross-domain generalization.
- The 0.80 near-duplicate threshold is a practical control, not a proof that
  every possible near-duplicate was found.
- The original GBC/LR metrics have duplicate-leakage and model-selection
  limitations.

See:

- [research_v2/README.md](./research_v2/README.md)
- [research_v2/RESEARCH_REPORT.md](./research_v2/RESEARCH_REPORT.md)
