# Research Report: Leakage-Aware News Credibility Classification

## 1. Project background

The original News Credibility Classification Engine uses the ISOT Fake and Real
News dataset. It cleans article text, creates TF-IDF features, compares Logistic
Regression and Gradient Boosting, saves model artifacts, and exposes a Flask
deployment.

The original project is useful as a software demonstration, but the first
technical audit identified evaluation risks:

- exact deduplication occurred before final normalization;
- normalized train/test duplicates remained;
- the test set was used to compare and select models;
- no validation set was reserved;
- no cross-dataset evaluation existed;
- the legacy notebook used an unseeded shuffle and a non-stratified split;
- the original URL/HTML normalization sequence was not fully correct.

The `research_v2` pipeline was created separately to investigate these issues
without changing the original project or deployment.

## 2. Research objectives

The research_v2 objectives were to:

1. produce auditable, deterministic dataset preparation;
2. prevent exact and near-duplicate leakage across partitions;
3. create group-aware train, validation, and test partitions;
4. compare a small set of models using validation data only;
5. reserve the test set for one final ISOT evaluation;
6. evaluate the frozen selected model on an independent article-level dataset;
7. analyze the external generalization failure with feature weights and
   vocabulary coverage.

The model is evaluated as a **text-style binary classifier**. It is not a
fact-checking service.

## 3. Original methodology and confirmed limitations

### Confirmed from the original repository

- `Fake.csv` contains 23,481 rows and `True.csv` contains 21,417 rows.
- The original notebook assigns fake = 0 and real = 1 from the source file.
- It removes `title`, `subject`, and `date`.
- It uses a 75%/25% stratified random split with seed 42.
- It fits TF-IDF on training text and evaluates both LR and GBC.
- The test set is used to compare models and save GBC as the default.
- No separate validation set exists.
- No cross-dataset evaluation exists.
- The primary notebook's URL/HTML removal order is incorrect because
  punctuation replacement occurs before URL/HTML removal.
- The legacy copy notebook uses `data.sample(frac=1)` without a seed and a
  non-stratified split.

### Suspected limitations

- Publisher/source style may act as a shortcut.
- Subject and source distributions differ substantially between ISOT partitions.
- Temporal, editorial, and boilerplate patterns may remain in article text.
- The original test set may not represent current or unrelated news.

These are hypotheses, not proven causes.

## 4. ISOT preparation

### Source and initial counts

Official source:

- [University of Victoria ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)

The original source CSVs contain:

- Fake: 23,481 rows
- True: 21,417 rows
- Combined: 44,898 rows

### Preparation

`prepare_dataset.py`:

1. assigns deterministic IDs:
   - `fake_000001`, `fake_000002`, ...
   - `true_000001`, `true_000002`, ...
2. preserves original metadata for auditing;
3. removes null and blank text;
4. removes URLs and HTML before punctuation normalization;
5. removes Reuters datelines and Reuters identifiers;
6. applies final normalization;
7. removes articles that become empty;
8. detects exact normalized duplicates across the combined dataset;
9. removes same-label duplicate rows;
10. excludes conflicting-label duplicate groups.

The exact duplicate audit found:

- 5,370 duplicate groups;
- 5,869 same-label rows removed;
- zero conflicting-label groups.

The prepared ISOT dataset contains 38,312 articles:

- Fake: 17,390
- Real: 20,922

The prepared dataset hash is:

`6de9e7dbc70a5407dd5797d0704f327b0c1a8531e121e3ce154c44183e9219c4`

## 5. Near-duplicate grouping

`near_duplicate_detection.py` uses:

- five-word shingles;
- deterministic prefix filtering for candidates;
- exact Jaccard verification;
- threshold 0.80;
- connected components for duplicate-group assignment.

The candidate method is exhaustive for qualifying pairs under the configured
threshold, but it is not an all-pairs method. Common shingles can produce many
candidates. Exact Jaccard is calculated for every candidate. The method is
not approximate at the 0.80 threshold; it uses a prefix filter to avoid
unrestricted all-pairs comparison.

Verified results:

- Candidate pairs: 289,943
- Verified near-duplicate pairs: 120
- Affected articles: 215
- Duplicate groups: 101
- Mixed-label groups: 1
- Largest group size: 6
- Empty-shingle articles: 32

The mixed-label group `dup_group_010633` contains:

- `fake_010676`, label 0
- `true_003320`, label 1
- Jaccard similarity: 0.9474169741697416

The group was quarantined for manual review, not deleted.

## 6. Group-aware splitting

`split_dataset.py` uses deterministic greedy group stratification with seed 42.

Target ratios:

- Train: 70%
- Validation: 15%
- Test: 15%

Actual primary-experiment partitions:

| Partition | Articles | Ratio | Fake | Real |
|---|---:|---:|---:|---:|
| Train | 26,817 | 70.0000% | 12,172 | 14,645 |
| Validation | 5,746 | 14.9987% | 2,608 | 3,138 |
| Test | 5,747 | 15.0013% | 2,609 | 3,138 |

The mixed-label quarantine contains 2 articles, one from each label.

Isolation checks passed:

- article-ID overlap: 0;
- duplicate-group overlap: 0;
- exact normalized-text overlap: 0;
- verified near-duplicate pair crossings: 0;
- article conservation: passed;
- both labels present in every primary partition.

Only `normalized_text` is eligible as a predictive feature. Article IDs,
labels, source metadata, titles, dates, subjects, and duplicate-group IDs are
excluded from model features.

## 7. Model comparison and selection

The original unigram TF-IDF configuration was used:

- unigrams only;
- no stop-word list;
- L2 normalization;
- 89,358 training vocabulary features.

The training pipeline uses scikit-learn pipelines. TF-IDF is fitted exclusively
on training text.

The four experiments were:

1. majority-class DummyClassifier;
2. Logistic Regression using original reference parameters;
3. Gradient Boosting using original reference parameters;
4. Linear SVM with fixed configuration:
   - `C=1.0`
   - `loss="squared_hinge"`
   - `dual="auto"`
   - `max_iter=1000`
   - `random_state=42`

Selection rule, defined before experiments:

1. highest validation macro F1;
2. highest weighted F1;
3. lowest training duration;
4. lexicographically smallest experiment ID.

### Validation results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Dummy | 0.546119039331709 | 0.35321927059882935 | 0.3857995374657593 |
| Logistic Regression | 0.9799860772711452 | 0.9797864668531124 | 0.9799717444740534 |
| Gradient Boosting | 0.9787678384963453 | 0.9785538243903394 | 0.978751433233864 |
| Linear SVM | 0.9872955099199443 | 0.9871749961559355 | 0.9872896681396424 |

The LinearSVM was selected by validation macro F1.

## 8. Reserved ISOT test evaluation

The test partition was not used for model selection or tuning.

The existing `linear_svc_unigram.joblib` artifact was loaded without retraining.

Results:

- Test articles: 5,747
- Accuracy: **98.62536975813468%**
- Macro F1: **0.9861247605634689**
- Weighted F1: **0.9862478791238612**
- Correct predictions: 5,668
- Incorrect predictions: 79

Confusion matrix:

```text
                Predicted 0    Predicted 1
Actual 0             2557            52
Actual 1               27          3111
```

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Fake, 0 | 0.9895510835913313 | 0.9800689919509391 | 0.984787213556711 | 2,609 |
| Real, 1 | 0.9835599114764464 | 0.9913957934990439 | 0.9874623075702269 | 3,138 |

This is a strong within-corpus result, but it is not evidence of factual
verification ability.

## 9. FA-KES external dataset

Official source:

- [FA-KES Zenodo record 2607278](https://zenodo.org/records/2607278)

The official record describes FA-KES as a labeled dataset around the Syrian
War. The official documentation maps:

- 0 = fake
- 1 = credible

The downloaded CSV has:

- 804 articles;
- 378 fake and 426 credible;
- 804 article bodies;
- no missing body values.

The official MD5 matched:

`55d0ec452440a4ed46aac1e330b40e83`

The file SHA-256 is:

`90822dc38d080fa220960d4b7c704fb66adba0feaf038ab44e56ec4d6f2e15ab`

Internal exact duplicate handling found:

- 3 same-label duplicate rows removed;
- 12 conflicting-label groups excluded;
- 27 conflicting-label rows excluded.

The prepared external dataset contains 771 articles:

- Fake: 362
- Credible: 409

The prepared hash is:

`952f5b249573755fb26d1567ba8081b683feecfb2d6e2d005b7e136ec46cf0d2`

### Cross-dataset overlap

The overlap check used all 38,312 grouped ISOT articles, including the
quarantined articles.

Results:

- Exact normalized overlap: 0
- Near-duplicate overlap pairs: 3
- Near-duplicate overlap articles: 3

The three near-overlap articles were excluded.

The 0.80 threshold is a practical control, not proof that every possible
near-duplicate has been found.

## 10. Frozen external evaluation

The existing LinearSVM pipeline was loaded without retraining or refitting.

FA-KES result:

- Accuracy: **52.52918287937743%**
- Balanced accuracy: **0.49971295033027596**
- Macro F1: **0.40471107435784925**
- Weighted F1: **0.4210433379269803**
- Correct predictions: 405
- Incorrect predictions: 366
- Inference time: 0.1478802999772597 seconds

Confusion matrix:

```text
                Predicted 0    Predicted 1
Actual 0              29            333
Actual 1              33            376
```

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Fake, 0 | 0.46774193548387094 | 0.08011049723756906 | 0.13679245283018868 | 362 |
| Credible, 1 | 0.5303244005641748 | 0.9193154034229829 | 0.6726296958855098 | 409 |

The fake-class recall is only 8.01%.

### Fixed majority baseline

The ISOT training majority label is 1.

The fixed baseline predicts class 1 for every FA-KES article:

- Accuracy: 53.04798962386511%
- Balanced accuracy: 0.5
- Macro F1: 0.3466101694915254
- Weighted F1: 0.36773945349425136

The frozen LinearSVM did not beat the baseline in accuracy, although it had
higher macro and weighted F1.

## 11. Error analysis

### Feature weights

The fitted LinearSVC has classes `[0, 1]`.

- Positive coefficient → class 1
- Negative coefficient → class 0

Strongest positive examples:

- `said`: 7.799157958550632
- `on`: 4.347004255966706
- `wednesday`: 2.7210438601945746
- `republican`: 2.425705181291749

Strongest negative examples:

- `via`: -8.539108042389001
- `read`: -4.178759721325931
- `gop`: -3.322438888876094
- `image`: -3.2756831123375605

These weights show association, not causation. They are not probabilities.

### Vocabulary coverage

Using the existing fitted vectorizer and analyzer:

| Dataset | Tokens | Known | OOV | OOV rate |
|---|---:|---:|---:|---:|
| ISOT test | 2,205,343 | 2,194,094 | 11,249 | 0.5101% |
| FA-KES | 229,871 | 224,761 | 5,110 | 2.2230% |

FA-KES OOV rate is approximately 4.36 times the ISOT test rate.

### Possible shortcut learning

Observed evidence:

- large ISOT-to-FA-KES performance drop;
- fake recall of only 8.01%;
- 333 fake articles predicted as credible;
- higher FA-KES OOV rate;
- source/category concentration in FA-KES.

Hypotheses:

- publisher/source style may be encoded;
- Syrian War topics differ from ISOT topic patterns;
- Reuters-style datelines and boilerplate may shift vocabulary;
- FA-KES credibility labels differ from ISOT source-derived labels;
- residual near-duplicates below 0.80 may remain.

These hypotheses are not proven causes.

## 12. Research limitations

- The model does not verify factual truth.
- The 98.63% result is within-corpus and does not imply real-world reliability.
- FA-KES is a different domain and uses different labeling methodology.
- FA-KES label `1` means credible, not necessarily universally factual.
- The external set is small, with 771 prepared articles.
- The 0.80 near-duplicate threshold can miss some similar articles.
- The model may learn source and style shortcuts.
- LinearSVC decision scores are not calibrated probabilities.
- Cross-domain performance is one experiment, not a universal generalization
  claim.

## 13. Beginner-friendly explanation

The pipeline is a sequence of small steps:

1. Clean article text.
2. Give every article a stable ID.
3. Remove exact and near duplicates.
4. Keep complete duplicate groups in one partition.
5. Fit TF-IDF on training text only.
6. Train several classifiers.
7. Choose using validation macro F1.
8. Evaluate once on the reserved test set.
9. Evaluate the frozen pipeline on FA-KES.
10. Inspect feature weights and vocabulary differences.

TF-IDF counts how important a word is in one article relative to the corpus.
LinearSVM learns a coefficient for each word. A positive coefficient pushes
toward class 1 and a negative coefficient pushes toward class 0.

This is a model of text patterns, not a model of truth.

## 14. Future research directions

Justified next steps are:

- test a second independent article-level dataset;
- evaluate a temporal split;
- add publisher-held-out evaluation;
- compare unigram and bigram TF-IDF configurations;
- perform a small, predefined hyperparameter search using validation only;
- test calibrated probability models separately;
- add article-grouped cross-validation;
- examine source-specific errors and topic shifts;
- investigate whether removal of source boilerplate improves transfer.

These directions should remain separate from the frozen Phase 4.3 result.

## 15. Reproducibility

Requirements:

- pandas 3.0.6
- NumPy 2.5.3
- scikit-learn 1.9.1
- Joblib 1.6.0
- pytest 9.0.2

Windows PowerShell commands:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r research_v2\requirements.txt

python research_v2\prepare_dataset.py
python research_v2\near_duplicate_detection.py
python research_v2\split_dataset.py
python research_v2\train_models.py
python research_v2\evaluate_test.py
python research_v2\prepare_external_dataset.py
python research_v2\evaluate_external.py
python research_v2\error_analysis.py

python -m pytest research_v2\tests -q
```

Latest verified test run:

`27 passed in 2.19 seconds`

The documentation is based only on existing source code and generated audit,
metadata, prediction, metric, and feature-weight artifacts.
