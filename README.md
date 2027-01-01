# 🔐 Password Strength Classifier using Machine Learning

**[Live Demo](https://ishank-label-explorer.vercel.app/)** · [Database health](https://ishank-label-explorer.vercel.app/api/health)

The production client calls FastAPI on its own HTTPS origin. It reads the indexed trained model from an immutable SQLite database. The hosted release stores no submissions or predictions. Refresh the database by rebuilding the release when the source changes. No environment credentials are needed.

Install `requirements-api.txt`, run `python prepare_release.py ../server-release` with a new destination, then run `python -m uvicorn main:app` from that directory to preview. Deploy only that directory to the existing Vercel project. The database, client and API ship together.

## Next-stage engineering plan

[Engineering roadmap](ROADMAP.md) · Planned work in delivery order

1. Enforce the counts-only contract and clear stale results.
2. Keep the public image free of raw data and serialized pipelines.
3. Benchmark label agreement and monitor failures without retaining inputs.
4. Show a transparent counts preview for fictional examples.

## Self-hosted service

Use fictional examples only. The browser sends six character counts and never transmits the input string. SQLite stores daily totals for up to 31 days. It does not store individual requests or responses.

Use Python 3.12. Run `python -m pip install -r requirements-api.txt`, then `python -m uvicorn service:app --no-access-log`. Visit [the client](http://127.0.0.1:8000/) and [database health](http://127.0.0.1:8000/api/health). The client uses same-origin API routes. It has no offline fallback.

For hosting, build `Dockerfile.service` and mount a writable persistent volume at `/data` owned by UID 10001. Set `APP_DB` to the database path and `PORT` to the listening port. Use HTTPS, enforce a request body limit and rate limits at the proxy, disable request body logging, and keep separate storage per environment. No credentials belong in client files.

## Legacy browser version and training notes

The former Pages address redirects to the hosted service. Run the older offline client locally from `web/`.

**Local offline edition**

Use fictional examples only. The browser uses a separate scikit-learn logistic regression model on six counts from the first 50,000 eligible rows. This demonstrates dataset labels, not real-world password security. It never submits the input. Serve `web/` with `python -m http.server 8000 --directory web` and retrain with `python train_browser.py` after installing scikit-learn. No environment variables are needed. Deploy only `web/`. Keep the separate FastAPI and Streamlit versions local and use only trusted model files.


![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-670K%20Passwords-purple?style=flat-square)

> A machine learning pipeline that classifies password strength into **Weak**, **Medium**, or **Strong** using character-level TF-IDF features with Logistic Regression and Gradient Boosting classifiers.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Design](#-system-design)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [Model Architecture](#-model-architecture)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Results](#-results)
- [Usage](#-usage)
- [Dependencies](#-dependencies)
- [Acknowledgements](#-acknowledgements)

---

## 🧠 Overview

The following sections describe the separate local research pipelines. Only the six-count label model is exposed by the live service.

Password security is a critical component of digital safety. This project builds a supervised machine learning model trained on 670,000 real-world passwords to predict password strength. It leverages **character-level TF-IDF vectorization** to extract meaningful patterns from raw password strings and feeds them into classification models.

**Key Capabilities:**
- Classifies passwords as `Weak (0)`, `Medium (1)`, or `Strong (2)`
- Trained on a diverse, real-world dataset of 670K passwords
- Supports interactive strength prediction via CLI
- Evaluates models using Accuracy, Precision, Recall, and F1-Score

---

## 🏗 System Design

```
┌──────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                               │
│              Raw Password String (e.g. "P@ssw0rd!")              │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                    PREPROCESSING LAYER                           │
│  • Drop null/missing rows                                        │
│  • Label encoding: Weak=0, Medium=1, Strong=2                    │
│  • Train/Test Split (80/20)                                      │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                  FEATURE ENGINEERING LAYER                       │
│  • Character-level TF-IDF Vectorizer                             │
│  • Analyzer: 'char'  |  N-gram Range: (1, 3)                    │
│  • Captures: digits, symbols, uppercase, lowercase patterns      │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                      MODEL LAYER                                 │
│                                                                  │
│   ┌─────────────────────┐    ┌──────────────────────────────┐   │
│   │  Logistic Regression│    │  Gradient Boosting Classifier│   │
│   │  (Baseline Model)   │    │  (Ensemble Model)            │   │
│   └─────────┬───────────┘    └──────────────┬───────────────┘   │
│             └──────────────┬────────────────┘                   │
└──────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                     EVALUATION LAYER                             │
│  Accuracy | Precision | Recall | F1-Score | Confusion Matrix     │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                      OUTPUT LAYER                                │
│         Predicted Class: Weak / Medium / Strong                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset

**Source:** [Kaggle - Password Strength Dataset](https://www.kaggle.com/)

| Property       | Details                          |
|----------------|----------------------------------|
| Total Records  | ~670,000 passwords               |
| Features       | `password`, `strength`           |
| Target Classes | 0 = Weak, 1 = Medium, 2 = Strong |
| Missing Values | Dropped during preprocessing     |

**Strength Label Criteria:**

| Label | Class   | Example Characteristics                          |
|-------|---------|--------------------------------------------------|
| `0`   | Weak    | Short, no symbols, dictionary words              |
| `1`   | Medium  | Mix of letters/numbers, moderate length          |
| `2`   | Strong  | Long, symbols, digits, mixed case, high entropy  |

---

## ⚙️ Feature Engineering

Raw passwords are converted to numerical vectors using **character-level TF-IDF**:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    analyzer='char',        # Character-level tokenization
    ngram_range=(1, 3),     # Unigrams, bigrams, trigrams
    sublinear_tf=True       # Apply log normalization
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
```

**Why character-level TF-IDF?**
- Captures structural patterns like `@`, `!`, `123`, `aaa`
- No need for manual feature crafting (length, digit count, etc.)
- Generalizes well to unseen password structures

---

## 🤖 Model Architecture

### 1. Logistic Regression *(Baseline)*
- Fast, interpretable
- Suitable for high-dimensional sparse TF-IDF vectors
- Multi-class via `softmax` / one-vs-rest

### 2. Gradient Boosting Classifier *(Ensemble)*
- Builds sequential decision trees to minimize classification error
- Higher accuracy at the cost of training time
- Handles non-linear patterns in character sequences

---

## 📁 Project Structure

- `client/app.js` constructs a six-count request. `service.py` validates the array and scores it.
- `train_browser.py` creates `web/model.json`. `prepare_release.py` packages the hosted API.
- `src/models/train.py` and `src/models/predict.py` implement the separate local TF-IDF pipelines.
- `api/app.py` and `ui/app.py` belong to the local model experiments. Keep those endpoints private.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Ishank2301/Password-Strength-Checker-Using-ML.git
cd Password-Strength-Checker-Using-ML

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the Project

For the hosted model follow the release instructions above. For separate local experiments, `python src/models/train.py` reads `data/processed/password_features.csv` and writes fitted pipelines to `models/`. Rebuild only from authorized data in an isolated environment. Back up any existing artifacts first.

## 📈 Results

Report held-out metrics separately for each pipeline. The hosted label model uses aggregated counts, while the local pipelines consume strings. Their outputs describe dataset classes only.

## 🖥️ Usage

Use `python src/models/predict.py` with trusted, locally trained artifacts and fictional examples. Never enter a real credential. Do not publish the source CSV, interactive inputs or serialized research models with the hosted service.

## 📦 Dependencies

```txt
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
seaborn>=0.11.0
matplotlib>=3.4.0
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 🙏 Acknowledgements

- [Kaggle Password Strength Dataset](https://www.kaggle.com/) — for the labeled password corpus
- [scikit-learn](https://scikit-learn.org/) — ML models and TF-IDF vectorizer
- [Seaborn](https://seaborn.pydata.org/) — data visualization
- The open-source community for their contributions to Python data science tooling

---

## 📄 License

This project is licensed under the [General License](LICENSE).

---


<p align="center">
  Made with ❤️ | Star ⭐ this repo if you found it useful!
</p>

## Container release

Run `docker compose --profile activity --profile immutable up --build --wait` with BuildKit. Port 8000 uses a named volume for daily counts only. Port 8001 runs a read-only indexed model with no activity storage. Both run as UID 10001. Use `python check_browser.py http://127.0.0.1:8001` with Playwright and Chrome. Stop with `docker compose --profile activity --profile immutable down`. Add `-v` only to discard a disposable test volume.

Push and pull requests run CI in GitHub Actions. To publish from the default branch, protect the production environment with reviewers, set VERCEL_TOKEN as a secret and VERCEL_ORG_ID and VERCEL_PROJECT_ID as environment variables, then manually dispatch Verify release. This builds a fresh allowlisted directory and checks Vercel preview health before production. Keep the client and SQLite catalog together. If a prediction or health probe fails, use Vercel rollback to restore the previous deployment.
