# SpamProtector

SMS and email spam classifier powered by classical NLP and scikit-learn. Includes a Streamlit dashboard for interactive scanning and analytics, plus a FastAPI REST endpoint for integration.

## Features

- Real-time message classification (ham / spam) with confidence scores
- TF-IDF + metadata features with Multinomial Naive Bayes (best of NB / Random Forest / Extra Trees by precision)
- Insights dashboard: class balance, word clouds, distributions
- Batch CSV / Excel classification
- Optional REST API (`POST /predict`, `GET /health`)
- User feedback logging for future retraining

## Architecture

```
User / Client
    ├── Streamlit UI  (src/app.py)
    └── FastAPI       (src/api.py)
              └── classifier.py  →  models/*.pkl + metrics.json
Training: src/train.py  →  models/
```

## Dataset

Trained on the module of [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection) (Almeida & Gómez Hidalgo). The labeled corpus is included under `data/` (`spam.csv` is tab-separated despite the extension).

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

## Setup

```bash
cd spam-classifier
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

NLTK corpora are also listed in `nltk.txt` for Heroku-style builds.

## Run

### Streamlit UI (primary)

```bash
streamlit run src/app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`).

### REST API

From the project root:

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Or:

```bash
python -m src.api
```

The API binds to **localhost** by default. Use `--host 0.0.0.0` only when you intentionally expose it on a network.

### Retrain

```bash
python src/train.py
```

This writes `models/model.pkl`, `vectorizer.pkl`, `label_encoder.pkl`, `model_name.txt`, and `metrics.json` (used by the Model Performance page).

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Classify a message |

**Request**

```json
{
  "message": "Congratulations! You won a free iPhone."
}
```

**Response**

```json
{
  "label": "spam",
  "confidence": 0.91,
  "model": "MultinomialNB",
  "is_spam": true
}
```

Messages must be non-empty and at most 10,000 characters.

**Example**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"Your message here\"}"
```

Interactive docs: `http://127.0.0.1:8000/docs`

## Project layout

```
spam-classifier/
├── data/                 # Training corpus
├── feedback/             # Runtime feedback (gitignored *.jsonl)
├── models/               # Trained artifacts + metrics.json
├── src/
│   ├── app.py            # Streamlit UI
│   ├── api.py            # FastAPI service
│   ├── classifier.py     # Inference (cached artifact load)
│   ├── train.py          # Training pipeline
│   ├── preprocessing.py  # Text transforms
│   ├── analytics.py      # Dataset insights
│   └── feedback.py       # Feedback store
├── requirements.txt
├── Procfile              # Streamlit deploy entry
├── setup.sh
└── nltk.txt
```

## Security notes

This project is intended for **local demos and learning**, not production spam filtering as-is.

- The API has **no authentication**. Do not expose it publicly without auth, rate limiting, and a reverse proxy.
- Model files are **pickles**. Only load artifacts you trust; malicious pickles can execute code on load.
- User feedback may contain personal message text; `feedback/*.jsonl` is gitignored.
- Message length is capped to reduce abuse of CPU/memory during classification.

## Deploy (Heroku-style)

`Procfile` runs Streamlit after `setup.sh` writes a Streamlit server config. Set the platform `PORT` as usual.

## License / attribution

Application code is provided as-is for educational use. Dataset rights remain with the UCI SMS Spam Collection authors; see `data/readme` for collection details.
