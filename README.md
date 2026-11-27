# Online Banking Fraud Detection

A Python and Flask educational project that classifies simulated banking transactions using supervised machine learning. Includes a browser form, a JSON REST API, a reproducible training pipeline and smoke tests.

## Architecture

```mermaid
flowchart TD
    A["Labeled CSV"] --> B["Stratified split"]
    B --> C["Training-only sampling"]
    C --> D["Preprocessing and model fitting"]
    D --> E["Validation and model selection"]
    E --> F["Held-out test evaluation"]
    E --> G["Saved scikit-learn pipeline"]
    H["Browser or Postman JSON"] --> I["Flask REST API"]
    G --> I
    I --> J["Classification response"]
```

## Run locally

Install Python 3.10+ (3.12 recommended). From the repository folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project downloads [Synthetic Financial Datasets For Fraud Detection (PaySim)](https://www.kaggle.com/datasets/ealaxi/paysim1) from Kaggle using KaggleHub. It contains simulated mobile-money transactions rather than private banking records. Required columns are `type`, `amount`, `step` and binary label `isFraud`.

The dataset author specifically cautions against the use of transaction balance columns because fraud cancellation can leak the outcome. This implementation excludes all balance fields, identifiers and the pre-existing fraud flag.

```powershell
.\.venv\Scripts\python.exe train.py --kaggle
.\.venv\Scripts\python.exe app.py
```

If you already downloaded the dataset, use `python train.py path/to/dataset.csv` instead. The trainer writes `models/fraud_pipeline.joblib` and `models/fraud_pipeline.metrics.json`. Run Flask after training, and open http://127.0.0.1:5000. The browser form sends requests to the API. The server binds to the local machine by default.

The earlier pickled model remains in repository history. The revised app uses only a pipeline trained with the new training code. Do not load untrusted serialized models.

## REST API

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | /api/health | 200 if a model is available, 503 otherwise |
| POST | /api/predict | 200 with a classification |
| POST | /predict | Alias for the JSON endpoint |

In Postman, select POST, enter `http://127.0.0.1:5000/api/predict`, and set Body > raw > JSON:

```json
{
  "transaction_type": "PAYMENT",
  "amount": 50,
  "step": 12
}
```

A successful prediction returns a JSON object with `prediction` (either `potential_fraud` or `legitimate`) and `model_prediction` (1 or 0). Actual classification depends on the trained model.

Invalid fields or malformed JSON return 400, a non-JSON request returns 415, an oversized request returns 413 and missing model returns 503.

## Handling imbalanced data

Fraud examples are rare in the original dataset. The pipeline:

1. Uses stratified splits with 70% training, 15% validation and 15% test.
2. Retains minority-class examples and randomly downsamples the majority class only within the training split, with a reproducible seed. Validation and test keep their original class distribution.
3. Applies one-hot encoding to transaction type and scaling to the numeric features inside each fitted pipeline.
4. Compares class-weighted Logistic Regression, Decision Tree and Random Forest.
5. Selects the model using validation average precision and chooses its classification cutoff by validation fraud-class F1.
6. Evaluates the selected model using both its default and validation-selected cutoff on the same test split, without using test labels to choose the cutoff.
7. Reports accuracy, fraud-class precision, recall, F1, average precision (PR summary), ROC-AUC, class distributions and confusion matrix.

The first successful run trained on 6,362,620 simulated records (8,213 labeled fraud, about 0.129%). Default-cutoff Random Forest had poor fraud precision despite high recall. The revised trainer selects the cutoff on validation data and compares it on the held-out test set. The test split is reused for that comparison, so it is not a fresh independent benchmark. Synthetic test fixtures only verify that the code works together.

## Verified training results

GitHub Actions successfully downloaded and trained on PaySim on 27 November 2026. The dataset contains 6,362,620 simulated transactions, including 8,213 labeled fraud cases (0.129%). The selected model was Random Forest.

| Held-out metric | Default cutoff | Validation-selected cutoff |
| --- | ---: | ---: |
| Accuracy | 91.35% | 99.85% |
| Fraud precision | 1.27% | 40.56% |
| Fraud recall | 85.96% | 26.87% |
| Fraud F1 | 0.025 | 0.323 |
| Average precision | 0.264 | 0.264 |
| ROC-AUC | 0.959 | 0.959 |

The cutoff was selected to improve fraud-class F1 using validation labels. The trade-off is fewer false alerts with lower fraud recall. Accuracy alone is misleading on this imbalanced dataset. These numbers describe this particular simulated dataset and split.

- [Full evaluation report](results/paysim_metrics.json)
- [Successful workflow and trained model artifact](https://github.com/sakthipriyadhanaraj/online-banking-fraud-detection/actions/runs/45974982037)
- [Download model ZIP](https://github.com/sakthipriyadhanaraj/online-banking-fraud-detection/actions/runs/45974982037/artifacts/15186726991) (sign in to GitHub if required; artifacts expire February 25, 2027). Extract the two files into `models/`, then run `app.py`. If the artifact expires, run the training command again.

## GitHub Actions

The workflow runs API and training-wiring tests, then trains on Kaggle PaySim when the training files change on `main` or when manually started. Download the `paysim-model` artifact from the successful run and extract its files into the local `models/` directory to run Flask without retraining.

## Dataset attribution

PaySim is published on Kaggle by Edgar Lopez-Rojas under CC BY-SA 4.0. Please cite E. A. Lopez-Rojas, A. Elmir and S. Axelsson, *PaySim: A financial mobile money simulator for fraud detection*, EMSS 2016. The raw dataset is downloaded separately and is not redistributed in this repository.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests exercise the JSON contract, input validation, health endpoint, training-only sampling and serialization using a small synthetic dataset.

To open the optional notebook, install JupyterLab in the virtual environment (`.\.venv\Scripts\python.exe -m pip install jupyterlab`) and launch it using `python -m jupyterlab` after activating that environment.

## Files

- `app.py` – Flask API and web page.
- `train.py` – model training, selection and holdout evaluation.
- `prediction.py` – saved decision rule.
- `download_dataset.py` – downloads the public Kaggle dataset.
- `Ml.ipynb` – notebook for exploring and training on PaySim.
- `templates/index.html` and `static/css/styles.css` – browser interface.
- `tests/` – automated checks.

This is a local educational prototype.  Predictions should be reviewed by a human before any financial decision.
