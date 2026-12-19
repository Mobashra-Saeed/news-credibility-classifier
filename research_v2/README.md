# research_v2: Reproducible News Credibility Research Pipeline

This directory contains a separate, read-only research pipeline for the
News Credibility Classification Engine. It does not replace or modify the
original notebooks, deployment files, model artifacts, or metrics.

The project studies whether a text classifier trained on the ISOT fake/real
news corpus transfers to FA-KES, an independently labeled Syrian War article
dataset. It is a text-pattern classification study, not a factual-verification
system.

## Research objective

The main questions are:

1. Can a TF-IDF + Linear SVM pipeline be evaluated with leakage-aware,
   group-aware data preparation?
2. Does validation-based model selection produce a useful frozen model?
3. Does that model generalize to a different article-level dataset?
4. Which text patterns and vocabulary differences may explain any failure?

The final result is intentionally reported honestly: the frozen model reached
98.63% accuracy on the reserved ISOT test set, but 52.53% accuracy on FA-KES.

## Dataset sources

- **ISOT Fake News Dataset:** University of Victoria ISOT Lab,
  [Fake News Detection Datasets](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- **FA-KES:** [Zenodo record 2607278](https://zenodo.org/records/2607278)

The original project uses `Fake.csv` and `True.csv` from ISOT. FA-KES is a
small article-level CSV with 804 rows and full article bodies. Its official
documentation maps label `0` to fake and label `1` to credible.

## Pipeline

1. `prepare_dataset.py`
   - Loads original ISOT CSVs.
   - Assigns deterministic article IDs.
   - Applies the same normalization function to all text.
   - Removes exact normalized duplicates.
   - Excludes conflicting-label duplicate groups.
   - Writes `output/cleaned_dataset.csv` and `dataset_audit.json`.

2. `near_duplicate_detection.py`
   - Uses five-word shingles.
   - Uses deterministic prefix filtering for candidate generation.
   - Computes exact Jaccard similarity for candidate pairs.
   - Forms connected components and assigns `duplicate_group_id`.
   - Writes `grouped_dataset.csv`, `near_duplicate_pairs.csv`, and
     `near_duplicate_audit.json`.

3. `split_dataset.py`
   - Quarantines the complete mixed-label group
     `dup_group_010633`.
   - Creates deterministic 70%/15%/15% train, validation, and test partitions.
   - Keeps complete duplicate groups within one partition.
   - Writes train, validation, test, quarantine, manifest, and audit files.

4. `train_models.py`
   - Fits a majority baseline, Logistic Regression, Gradient Boosting, and
     Linear SVM.
   - Uses scikit-learn pipelines so TF-IDF is fitted on training text only.
   - Selects the model with the highest validation macro F1.
   - Writes complete fitted pipelines and experiment metadata.

5. `evaluate_test.py`
   - Loads the selected frozen LinearSVC pipeline.
   - Evaluates only the reserved ISOT test partition.

6. `prepare_external_dataset.py`
   - Downloads/loads the official FA-KES CSV.
   - Verifies its official MD5 and SHA-256.
   - Applies the same normalization function used for ISOT.
   - Removes internal duplicates and cross-dataset overlaps.

7. `evaluate_external.py`
   - Loads the same frozen LinearSVC artifact.
   - Performs one FA-KES inference pass.
   - Compares with the ISOT test result and a fixed training-majority baseline.

8. `error_analysis.py`
   - Extracts strongest positive and negative LinearSVC coefficients.
   - Measures vocabulary coverage using the fitted vectorizer's analyzer.
   - Saves deterministic confusion-category examples and feature contributions.

## Verified results

### ISOT reserved test

The selected `linear_svc_unigram` pipeline achieved:

- Accuracy: **98.62536975813468%**
- Macro F1: **0.9861247605634689**
- Weighted F1: **0.9862478791238612**
- Confusion matrix:
  `[[2557, 52], [27, 3111]]`

### FA-KES external evaluation

The same frozen pipeline achieved:

- Accuracy: **52.52918287937743%**
- Balanced accuracy: **0.49971295033027596**
- Macro F1: **0.40471107435784925**
- Weighted F1: **0.4210433379269803**
- Fake-class recall: **0.08011049723756906**
- Confusion matrix:
  `[[29, 333], [33, 376]]`

The fixed majority baseline determined from ISOT training labels achieved
53.04798962386511% external accuracy. The LinearSVC did not beat that baseline
in accuracy.

## Windows PowerShell reproduction

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r research_v2\requirements.txt
```

Execute the research pipeline in this order:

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

Run all automated tests:

```powershell
python -m pytest research_v2\tests -q
```

The latest verified test run was **27 passed in 2.19 seconds**.

## Important limitations

- The model classifies text patterns; it does not verify factual truth.
- The 98.63% ISOT result is not evidence of reliable real-world fact-checking.
- FA-KES uses a different domain and labeling methodology.
- FA-KES labels mean fake versus credible, not exactly ISOT fake versus real.
- The near-duplicate threshold is 0.80; pairs below it are not removed.
- LinearSVC decision scores are not calibrated probabilities.
- The external model result is one cross-domain evaluation, not a general
  claim about all news domains.

See [RESEARCH_REPORT.md](./RESEARCH_REPORT.md) for the complete evidence,
confirmed issues, methodology, limitations, and future directions.
