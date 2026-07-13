# PhishGuard — Machine Learning Phishing URL Detector

> A final-year undergraduate project that classifies URLs as **legitimate or phishing** in real time using machine learning and a modern web interface.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Who Is This Project For?](#2-who-is-this-project-for)
3. [What Problem Does It Solve?](#3-what-problem-does-it-solve)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture](#5-system-architecture)
6. [Project Structure](#6-project-structure)
7. [The Dataset](#7-the-dataset)
8. [Feature Extraction — The Core of the System](#8-feature-extraction--the-core-of-the-system)
9. [Machine Learning Models](#9-machine-learning-models)
10. [Model Performance Results](#10-model-performance-results)
11. [The Web Application](#11-the-web-application)
12. [System Screenshots](#12-system-screenshots)
13. [Complete Setup Guide (From Scratch)](#13-complete-setup-guide-from-scratch)
14. [How to Train the Models](#14-how-to-train-the-models)
15. [How to Run the Application](#15-how-to-run-the-application)
16. [How to Use the Application](#16-how-to-use-the-application)
17. [Running Tests](#17-running-tests)
18. [File-by-File Code Reference](#18-file-by-file-code-reference)
19. [Common Errors and Fixes](#19-common-errors-and-fixes)
20. [Project Methodology](#20-project-methodology)
21. [Limitations and Future Work](#21-limitations-and-future-work)
22. [References](#22-references)

---

## 1. Project Overview

**PhishGuard** is a web-based phishing URL detection system that uses supervised machine learning to determine whether a given web address (URL) is **legitimate** or a **phishing attempt**. It was developed as a final-year undergraduate computer science project.

A phishing URL is a fraudulent web address designed to trick users into thinking they are visiting a legitimate website (like a bank or social media platform) when they are actually on a fake page designed to steal their credentials, personal data, or money.

This system tackles the phishing problem by:

1. **Extracting 30 numerical features** from any URL — things like its length, whether it uses an IP address instead of a domain name, whether it contains suspicious keywords, etc.
2. **Passing those features** into a trained machine learning classifier (Random Forest).
3. **Returning an instant prediction** — either `LEGITIMATE` or `PHISHING` — along with a confidence percentage.

The entire pipeline is exposed through a polished, cybersecurity-themed single-page web application that any user can interact with from their browser.

---

## 2. Who Is This Project For?

| Audience | How They Would Use It |
|----------|-----------------------|
| **General users** | Paste a suspicious link received in an email or message to check if it is safe before clicking |
| **Security researchers** | Study the 30-feature extraction methodology and extend the model |
| **Undergraduate students** | Learn how machine learning, web frameworks, and Python data science libraries work together in a real project |
| **Final-year project reviewers** | Assess a complete ML pipeline from data acquisition through model training to a live web interface |

---

## 3. What Problem Does It Solve?

Phishing attacks are one of the most common cyber threats globally. According to reports, billions of phishing emails are sent every day. While anti-virus tools and email filters help, users still encounter suspicious links through:

- Social media messages
- SMS (smishing)
- Email threads that bypass spam filters
- QR codes

PhishGuard provides a **fast, free, and easy-to-use second opinion**: paste any URL and know within seconds — without clicking it — whether it is suspicious. The analysis happens entirely on the server side using the URL's structural properties, meaning no network request to the actual URL is needed (except for one DNS resolution check).

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.11+ | Core programming language for all logic |
| **Web Framework** | [FastHTML](https://fastht.ml/) | Python-native HTML generation and ASGI web server |
| **UI Component Library** | [Faststrap](https://github.com/AnswerDotAI/faststrap) | Bootstrap 5 components wrapped for FastHTML |
| **Frontend Interactivity** | [HTMX](https://htmx.org/) | Handles the form submission and live result injection without writing JavaScript |
| **ASGI Server** | [Uvicorn](https://www.uvicorn.org/) | Production-grade server that runs the FastHTML application |
| **Machine Learning** | [scikit-learn](https://scikit-learn.org/) | Provides Random Forest and SVM classifiers, GridSearchCV, metrics |
| **Numerical Computing** | [NumPy](https://numpy.org/) | Array operations for feature vectors |
| **Data Manipulation** | [pandas](https://pandas.pydata.org/) | Loading and manipulating the CSV dataset |
| **Model Persistence** | [joblib](https://joblib.readthedocs.io/) | Saving and loading trained model files to/from disk |
| **HTTP Requests** | [requests](https://requests.readthedocs.io/) | Downloading the dataset from UCI automatically |
| **Testing** | [pytest](https://pytest.org/) | Running the unit test suite |
| **Styling** | Vanilla CSS (modular) | Custom dark cybersecurity theme via CSS variables |

### Why FastHTML instead of Flask or Django?

FastHTML is a modern Python web framework where HTML is generated using Python functions — there are no separate template files (like Jinja2 `.html` files). Every page element is a Python object. This makes the code cleaner and more Pythonic, especially for ML projects where the same Python environment generates both predictions and UI responses.

---

## 5. System Architecture

The system is built in four distinct layers that work together:

```
┌──────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE LAYER                       │
│                (Browser — Bootstrap 5 Dark UI)                    │
│      URL Input Form → HTMX POST /classify → Result Card          │
└─────────────────────────────┬────────────────────────────────────┘
                              │ HTTP POST (HTMX)
┌─────────────────────────────▼────────────────────────────────────┐
│                      APPLICATION LAYER                            │
│                    src/app.py  (FastHTML)                         │
│   GET /  → Full page render                                       │
│   POST /classify → classify_url() → _result_card() HTML fragment │
└──────────────┬──────────────────────────────┬────────────────────┘
               │                              │
┌──────────────▼────────────┐   ┌─────────────▼──────────────────┐
│   FEATURE EXTRACTION      │   │      MODEL LAYER               │
│   src/feature_extraction.py│  │   models/phishing_model.joblib  │
│   extract_features(url)    │   │   (Random Forest, 200 trees)   │
│   → numpy array [30 vals]  │   │   predict([features]) → 1/-1  │
└───────────────────────────┘   └────────────────────────────────┘
                                              │
┌─────────────────────────────────────────────▼──────────────────┐
│                          DATA LAYER                             │
│   data/phishing_dataset.csv  (11,055 rows, 30 feature cols)    │
│   models/model_results.json  (evaluation metrics from training) │
└────────────────────────────────────────────────────────────────┘
```

### Request Flow (Step by Step)

When a user pastes a URL and clicks **Scan URL**, the following sequence happens:

1. The browser sends an **HTTP POST** to `/classify` using HTMX (no page reload).
2. `app.py` receives the form data and calls `classify_url(url)`.
3. `classify_url()` calls `extract_features(url)` from `feature_extraction.py`.
4. `extract_features()` parses the URL and computes **30 numerical features**, returning a NumPy array.
5. The array is passed to the loaded **Random Forest model** (`_model.predict(features)`).
6. The model returns `1` (legitimate) or `-1` (phishing).
7. If the model supports it, `predict_proba()` returns a confidence percentage.
8. `app.py` builds a result HTML card (green for safe, red for phishing) and returns it.
9. HTMX injects the HTML fragment directly into the `#result-area` div without reloading the page.

---

## 6. Project Structure

```
PhishingDetector/
│
├── run.py                      # ← Entry point: start the web server here
├── requirements.txt            # ← All Python dependencies
│
├── src/                        # ← All source code lives here
│   ├── __init__.py             # Package exports for src module
│   ├── app.py                  # FastHTML web application (routes, UI, classification)
│   ├── feature_extraction.py   # 30-feature URL parser — the analytical core
│   ├── model_training.py       # ML training, evaluation, and persistence utilities
│   ├── train.py                # Training pipeline script (run once to build models)
│   └── generate_data.py        # Downloads UCI phishing dataset automatically
│
├── models/                     # ← Trained model files (binary)
│   ├── phishing_model.joblib   # Best model (Random Forest) — used by the app
│   ├── phishing_model_rf.joblib# Random Forest model file
│   ├── phishing_model_svm.joblib# SVM model file
│   └── model_results.json      # Training metrics stored as JSON
│
├── data/                       # ← Dataset files
│   ├── phishing_dataset.csv    # UCI Phishing Websites Dataset (11,055 rows)
│   ├── Training Dataset.arff   # Original ARFF format (Weka format)
│   └── convert_arff.py         # One-time script to convert ARFF → CSV
│
├── assets/                     # ← Static frontend assets
│   └── css/
│       ├── custom.css          # Entry point that imports all CSS partials
│       ├── _brand.css          # CSS custom properties (colours, spacing, radii)
│       ├── _layout.css         # Background gradients, shell, section spacing
│       ├── _surfaces.css       # Card styles, navbar, result card states
│       ├── _interactions.css   # Hover effects, badge states, animations
│       └── _typography.css     # Font sizes, weights, heading styles
│
├── tests/                      # ← Automated test suite
│   ├── __init__.py
│   └── test_features.py        # 18 unit tests for feature_extraction.py
│
├── docs/                       # ← Thesis documentation chapters
│   ├── Chapter 1 to 3.docx
│   └── Chapter 4 and 5.docx
│
├── CHAPTER_4_5_REFERENCE.md   # Detailed implementation reference for thesis
└── AGENTS.md                   # Quick-start commands reference
```

> **For new users:** The only files you ever need to touch are `requirements.txt` (to install dependencies), `src/train.py` (to train models once), and `run.py` (to start the app). Everything else runs automatically.

---

## 7. The Dataset

### Source

The project uses the **UCI Phishing Websites Dataset** compiled by:

> Mohammad, R. M., Thabtah, F., & McCluskey, L. (2015). *Phishing Websites Dataset*. UCI Machine Learning Repository. [https://archive.ics.uci.edu/ml/datasets/phishing+websites](https://archive.ics.uci.edu/ml/datasets/phishing+websites)

### Dataset Properties

| Property | Value |
|----------|-------|
| Total Instances | **11,055** URLs |
| Total Features | **30** per URL |
| Legitimate URLs | 6,157 (55.7%) |
| Phishing URLs | 4,898 (44.3%) |
| Label column | `Result` — values: `1` (legitimate), `-1` (phishing) |
| Feature Encoding | All features use `-1`, `0`, or `1` (ordinal encoding) |
| File format | Originally `.arff` (Weka format), converted to `.csv` for this project |

### What is ARFF?

ARFF stands for **Attribute-Relation File Format**. It is used by the Weka machine learning tool. The `data/convert_arff.py` script was used once to convert the original `Training Dataset.arff` to `phishing_dataset.csv`, which is what scikit-learn reads.

### Data Split

The dataset is split into three partitions using **stratified splitting** (equal class proportions in each split):

| Partition | Instances | Percentage | Purpose |
|-----------|-----------|-----------|---------|
| **Training** | 7,738 | 70% | Used to fit the model |
| **Validation** | 1,658 | 15% | Used during hyperparameter tuning |
| **Test** | 1,659 | 15% | Final, held-out evaluation — never seen during training |

Stratified splitting means the ratio of phishing to legitimate URLs is maintained in each split. This prevents the model from accidentally being evaluated on an unbalanced subset.

### Automatic Download

If `data/phishing_dataset.csv` does not exist when you run training, the system automatically downloads it from the UCI repository. This is handled by `src/generate_data.py`:

```python
# The download function tries two sources:
UCI_DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00559/..."
FALLBACK_URL = "https://raw.githubusercontent.com/nickoalas/phishing-dataset/master/phishing.csv"
```

If both fail (no internet connection), the error message tells you exactly where to download manually.

---

## 8. Feature Extraction — The Core of the System

**File:** `src/feature_extraction.py`

This is the intellectual heart of the project. The function `extract_features(url: str) -> np.ndarray` takes any URL string and returns a **NumPy array of 30 float values**, each encoded as `-1` (legitimate indicator), `0` (neutral/unknown), or `1` (phishing indicator).

This encoding matches the training data, which means the real-time extracted features can be fed directly into the trained model.

### How URL Parsing Works

```python
from urllib.parse import urlparse

parsed = urlparse("https://www.example.com:8080/path?q=1")
# parsed.scheme   → "https"
# parsed.hostname → "www.example.com"
# parsed.port     → 8080
# parsed.path     → "/path"
# parsed.query    → "q=1"
```

The parser automatically handles edge cases like URLs without a scheme (`example.com`) by prepending `http://` before parsing.

### The 30 Features — Detailed Breakdown

| # | Feature Name | What It Checks | Phishing → `1` When |
|---|-------------|----------------|---------------------|
| 0 | URL Length | Total character count of the URL | ≥ 54 characters |
| 1 | IP in Hostname | Is the hostname an IPv4 address (e.g. `192.168.1.1`)? | IP address detected |
| 2 | @ Symbol | The `@` character causes browsers to ignore everything before it — a common redirect trick | `@` present in URL |
| 3 | Subdomain Depth | Number of subdomain levels (e.g. `a.b.c.example.com` has 2 subdomains beyond `www`) | ≥ 2 subdomain levels |
| 4 | Double-Slash Redirect | `//` appearing more than once in the URL (excluding `http://`) indicates a redirect | `//` count > 1 |
| 5 | Hyphen in Hostname | Legitimate brands rarely use hyphens in their domain (e.g. `paypal-verify.com`) | `-` in hostname |
| 6 | Non-Standard Port | Port numbers like `:8080` or `:4443` suggest a non-standard server | Port present |
| 7 | Repeated Characters | Sequences like `---`, `...`, `___` in the hostname | Regex `[-_.]{2,}` matches |
| 8 | URL Shortener | Known shortening services (bit.ly, tinyurl.com, etc.) hide real destinations | Hostname is a shortener |
| 9 | Email in URL | An email address pattern inside the URL itself | Email regex matches URL |
| 10 | Abnormal URL | `http://` or `https://` appearing inside the path or query string | Embedded scheme found |
| 11 | Short Domain Name | Very short main domain names (≤ 5 characters) are more common in phishing | Main domain ≤ 5 chars |
| 12 | DNS Resolution Failure | Performing an actual DNS lookup — if it fails, the domain is likely fake | `socket.getaddrinfo()` throws |
| 13 | IP Pattern Anywhere | An IP address pattern (`x.x.x.x`) anywhere in the full URL | IP regex matches URL |
| 14 | Very Long URL | Phishing URLs are often very long to bury the real domain | ≥ 75 characters |
| 15 | Non-HTTPS Scheme | HTTPS is secure; HTTP is not; missing scheme is suspicious | `http://` or no scheme |
| 16 | Suspicious Keywords | Words like `login`, `signin`, `bank`, `verify`, `account`, `secure`, `confirm` | Any keyword present |
| 17 | Phishing Bait Words | Reward lure words: `free`, `win`, `prize`, `lottery`, `winner`, `gift`, `reward`, `claim` | Any word present |
| 18 | Percent-Encoding Density | `%XX` encoding is used by attackers to obfuscate URLs | `%` appears > 2 times |
| 19 | Query String Presence | `?` in URL — parameters can be used for phishing payloads | `?` present |
| 20 | Excessive Parameters | Many `=` signs indicate many parameters — unusual for login pages | `=` count > 3 |
| 21 | Multiple Query Parameters | Many `&` signs — excessive for normal pages | `&` count > 2 |
| 22 | Suspicious TLD | Top-level domains popular with phishers: `.xyz`, `.tk`, `.ml`, `.ga`, `.cf`, `.gq`, `.pw`, `.top` | TLD in suspicious list |
| 23 | Long Hostname Token | A continuous alphanumeric string ≥ 30 characters in the hostname (e.g. random hashes) | Regex `[a-zA-Z0-9]{30,}` matches |
| 24 | Brand Impersonation Keywords | Legitimate-sounding brand names used in phishing domains: `paypal`, `microsoft`, `apple`, `google`, `amazon`, `certificate`, `security` | Any brand keyword in URL |
| 25 | Excessive Path Slashes | More than 3 forward slashes in the path suggests deeply nested fake structure | `/` count in path > 3 |
| 26 | Credential Keywords | Words associated with data harvesting: `password`, `passwd`, `pwd`, `username`, `credential`, `otp` | Any keyword present |
| 27 | Email Submission | `mailto:` in the URL suggests the form submits data to an email address instead of a server | `mailto:` detected |
| 28 | Status Bar Manipulation | JavaScript event handlers in the URL that could modify what appears in the browser status bar | `onmouseover`, `onfocus`, `javascript:` found |
| 29 | Right-Click Blocking | Patterns that disable right-click to prevent users from inspecting the page | `oncontextmenu`, `return false` found |

### Feature Encoding Convention

All features follow this consistent convention inherited from the UCI dataset:

| Value | Meaning |
|-------|---------|
| **`1`** | Phishing indicator (suspicious signal detected) |
| **`-1`** | Legitimate indicator (no suspicious signal) |
| **`0`** | Neutral / cannot determine (e.g. unknown scheme) |

This consistent encoding allows any ML classifier to work with the feature vectors without additional normalisation.

### Example: Analysing a Phishing URL

```
URL: http://192.168.1.1.login-verify.xyz/secure/account?password=1&otp=2&user=a
```

| Feature | Value | Why |
|---------|-------|-----|
| URL Length (≥54) | `1` | URL is long |
| IP in URL | `1` | `192.168.1.1` detected |
| Hyphen in hostname | `1` | `login-verify` has a hyphen |
| Suspicious TLD | `1` | `.xyz` is in the suspicious TLD list |
| Suspicious keywords | `1` | `login`, `secure`, `account` all present |
| Credential keywords | `1` | `password`, `otp` present |
| Excessive parameters | `1` | Three `=` signs |
| HTTP scheme | `1` | Not HTTPS |
| Excessive slashes | `1` | Path has 3 levels |

The model receives a vector with many `1` values → high probability of **PHISHING**.

---

## 9. Machine Learning Models

**File:** `src/model_training.py` | **Training script:** `src/train.py`

### Why These Two Models?

Two classifiers were chosen to allow a direct, controlled comparison:

1. **Random Forest** — An ensemble method that combines many decision trees. Each tree votes on the classification and the majority wins. Naturally handles non-linear relationships and provides feature importance scores.

2. **Support Vector Machine (SVM)** — Finds the hyperplane that maximally separates the two classes. With the RBF (Radial Basis Function) kernel, it handles non-linear boundaries efficiently. Well-studied in phishing detection literature.

### Hyperparameter Tuning

Rather than using default parameters (which are often suboptimal), the training pipeline uses **GridSearchCV with 5-fold cross-validation** to find the best configuration.

#### What is Cross-Validation?

In 5-fold cross-validation, the training data is split into 5 equal parts. The model trains on 4 parts and validates on the remaining 1. This process repeats 5 times with a different validation fold each time. The final score is the **average accuracy** across all 5 folds. This gives a more reliable estimate than a single train/validate split.

#### Random Forest Parameter Grid

| Parameter | Values Tested | Meaning |
|-----------|---------------|---------|
| `n_estimators` | 50, 100, **200** | Number of trees in the forest |
| `max_depth` | None, 10, **20**, 30 | Maximum depth each tree can grow |
| `min_samples_split` | **2**, 5, 10 | Minimum samples needed to split a node |
| `min_samples_leaf` | **1**, 2, 4 | Minimum samples required at a leaf node |

**Best parameters found:** `n_estimators=200, max_depth=20, min_samples_split=2, min_samples_leaf=1`

#### SVM Parameter Grid

| Parameter | Values Tested | Meaning |
|-----------|---------------|---------|
| `C` | 0.1, 1.0, **10.0** | Regularisation — higher C = harder margin (less tolerant of misclassification) |
| `kernel` | **rbf**, linear | Kernel function: rbf handles non-linear boundaries |
| `gamma` | **scale**, auto | Kernel coefficient — `scale` uses `1/(n_features × var(X))` |

**Best parameters found:** `C=10.0, kernel='rbf', gamma='scale'`

### Training Process (What `src/train.py` Does)

```
Step 1: Download dataset → data/phishing_dataset.csv (if not present)
Step 2: Load CSV → split features (X) and labels (y)
Step 3: Stratified split → 70% train, 15% validation, 15% test
Step 4: GridSearchCV on training set → best RF params
Step 5: GridSearchCV on training set → best SVM params
Step 6: Retrain RF on train+validation with best params
Step 7: Retrain SVM on train+validation with best params
Step 8: Evaluate both models on the held-out test set
Step 9: Pick the winner (higher F1-score) as the default model
Step 10: Save all models to models/ and metrics to model_results.json
```

> **Why retrain on train+validation?** After finding the best hyperparameters using the validation set, we use all available labelled data (train + validation) to train the final model. The test set was never seen during this process, so it gives an unbiased performance estimate.

### Model Persistence

Models are saved using `joblib.dump()` as `.joblib` files. This is the recommended way to persist scikit-learn models because it efficiently serialises Python objects including NumPy arrays. The loaded model is cached in memory as `_model` in `app.py`, so every URL classification is fast — no disk read after startup.

---

## 10. Model Performance Results

These are the **actual results** from the training run, stored in `models/model_results.json`:

### Comparison on Held-Out Test Set (1,659 instances)

| Metric | Random Forest | SVM | Difference |
|--------|:------------:|:---:|:----------:|
| **Accuracy** | **97.89%** | 97.17% | RF +0.72% |
| **Precision** | **97.95%** | 97.30% | RF +0.65% |
| **Recall** | **98.27%** | 97.62% | RF +0.65% |
| **F1-Score** | **98.11%** | 97.46% | RF +0.65% |

> **Best Model: Random Forest** (selected by highest F1-score)

### Understanding the Metrics

| Metric | What It Means in This Context |
|--------|-------------------------------|
| **Accuracy** | Of all 1,659 URLs tested, what fraction were correctly classified? |
| **Precision** | Of all URLs predicted as phishing, what fraction were actually phishing? (Low precision = many legitimate sites wrongly blocked) |
| **Recall** | Of all actual phishing URLs, what fraction did the model catch? (Low recall = dangerous — phishing sites go undetected) |
| **F1-Score** | Harmonic mean of precision and recall — the balanced measure used to select the best model |

### Confusion Matrices

**Random Forest:**

|  | Predicted: Legitimate | Predicted: Phishing |
|--|:---------------------:|:-------------------:|
| **Actual: Legitimate** | 716 ✅ True Negatives | 19 ❌ False Positives |
| **Actual: Phishing** | 16 ❌ False Negatives | 908 ✅ True Positives |

**SVM:**

|  | Predicted: Legitimate | Predicted: Phishing |
|--|:---------------------:|:-------------------:|
| **Actual: Legitimate** | 710 ✅ True Negatives | 25 ❌ False Positives |
| **Actual: Phishing** | 22 ❌ False Negatives | 902 ✅ True Positives |

**Key insight:** Random Forest missed only **16 phishing URLs** (false negatives) versus SVM's **22** — critical for a security application where missed phishing is the worst outcome.

### Why Random Forest Wins

1. Higher F1-score (0.9811 vs 0.9746)
2. Better recall — fewer real phishing URLs slip through
3. Lower false positive rate — fewer legitimate sites are wrongly flagged
4. Provides `predict_proba()` for confidence percentages (SVM needs extra configuration for this)
5. Naturally robust to outlier features and handles the mixed feature types well

---

## 11. The Web Application

**File:** `src/app.py`

### Framework: FastHTML + HTMX

The web app is built entirely in Python using **FastHTML**. There are no HTML template files — every page element is a Python object. For example:

```python
# This Python code...
H1("Detect Phishing URLs", cls="phish-hero-title")

# ...generates this HTML:
# <h1 class="phish-hero-title">Detect Phishing URLs</h1>
```

**HTMX** handles the scan form submission. When you click "Scan URL", HTMX sends a POST request to `/classify` in the background, receives the HTML fragment response, and inserts it into `#result-area` — all without reloading the page.

### Application Routes

| Route | Method | Handler | What It Does |
|-------|--------|---------|-------------|
| `/` | GET | `home()` | Renders the full single-page application |
| `/classify` | POST | `classify()` | Receives URL from form, returns result HTML card |
| `/assets/*` | GET | (static) | Serves CSS files from `assets/` directory |

### UI Sections (What You See on the Page)

1. **Navbar** — Sticky top bar with "PhishGuard" branding and "ML-Powered URL Analysis" label
2. **Hero Section** — Title and description explaining what the tool does
3. **Scan Form** — URL input field + "Scan URL" button with loading spinner
4. **Result Area** — Empty state initially; shows green/red result card after scanning
5. **Model Performance Section** — Metrics table comparing RF vs SVM, plus stat cards (dataset size, feature count, best model, split ratio)
6. **Feature Pipeline Section** — Six cards explaining the feature categories
7. **Footer** — Project credits and data source acknowledgement

### UI Theme

The app uses a custom dark cybersecurity theme defined in `assets/css/_brand.css`:

```css
:root {
  --phish-primary:  #0d6efd;    /* Bootstrap blue */
  --phish-danger:   #dc3545;    /* Alert red */
  --phish-success:  #198754;    /* Safe green */
  --phish-shell:    #0a1628;    /* Deep navy background */
  --phish-surface:  rgba(13, 24, 44, 0.82);  /* Semi-transparent card surface */
}
```

The background uses layered radial gradients creating a blue-accented dark aesthetic, with a subtle grid mesh overlay for the "cyber" feel.

---


---

## 12. System Screenshots

Here are the actual screenshots of the PhishGuard application in action, demonstrating its visual style, responsive layout, and classification capabilities:

### A. Desktop Interface — Home Page
This shows the cybersecurity-themed dark UI, the search form, the model performance dashboard comparison, and the feature extraction pipeline cards:
![Desktop Home Page](screenshots/home_desktop.png)

### B. Legitimate URL Scan Example
Here is the result of scanning a legitimate URL (`https://www.google.com`). Notice the safe green theme badge and the confidence rating calculated by the Random Forest model:
![Legitimate Scan Result](screenshots/scan_legitimate.png)

### C. Phishing URL Scan Examples
#### Example 1: IP-based Phishing URL
Scanning a URL containing an IP address (`http://192.168.1.1.login-verify.xyz/secure/account?password=1&otp=2`) correctly flags it as phishing. The result card turns red:
![Phishing Scan Result](screenshots/scan_phishing.png)

#### Example 2: Brand Impersonation Phishing URL
Scanning `http://paypal.com.secure-account.tk/login/verify/account` which impersonates Paypal and uses a suspicious `.tk` TLD also flags it as phishing:
![Phishing Scan Result 2](screenshots/scan_phishing2.png)

### D. Model Performance Metrics Dashboard
The app dynamically displays the comparison results on the held-out test set between Random Forest and SVM, showing accuracy, precision, recall, and F1-score:
![Model Performance Dashboard](screenshots/model_metrics.png)

### E. Feature Extraction Pipeline Section
This displays the 6 feature category cards explaining the 30 structural and lexical signals analyzed for every scan:
![Feature Extraction Pipeline](screenshots/feature_pipeline.png)

### F. Mobile Interface (Responsive Layout)
PhishGuard is fully responsive and adjusts to mobile screen viewports (iPhone/Android width):
<div align="center">
  <img src="screenshots/home_mobile.png" width="375" alt="Mobile Home Page"/>
</div>


## 13. Complete Setup Guide (From Scratch)

This section walks you through **everything** you need to do to get the project running on a Windows machine — from installing Python to seeing the app in your browser.

---

### Step 1 — Install Python

You need Python **3.11 or higher**.

1. Go to [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Click **"Download Python 3.x.x"** (the big yellow button)
3. Run the installer
4. **IMPORTANT:** On the first screen, check **"Add Python to PATH"** before clicking Install Now

To verify the installation, open a terminal (PowerShell or Command Prompt) and run:

```powershell
python --version
# Expected output: Python 3.11.x  (or higher)
```

If it says `Python was not found`, you missed the "Add to PATH" step. Reinstall and check that box.

---

### Step 2 — Open the Project Folder

Open **PowerShell** or **Windows Terminal** and navigate to the project directory:

```powershell
cd C:\Users\Meshell\Desktop\FastHTML\PhishingDetector
```

Verify you're in the right place:

```powershell
ls
# You should see: run.py, requirements.txt, src/, models/, data/, etc.
```

---

### Step 3 — Create a Virtual Environment

A virtual environment is an isolated Python installation for this project only. It prevents dependency conflicts with other Python projects on your machine.

```powershell
python -m venv .venv
```

This creates a `.venv/` folder in the project directory. You only need to do this **once**.

---

### Step 4 — Activate the Virtual Environment

You must activate the virtual environment **every time** you open a new terminal to work on this project.

```powershell
.venv\Scripts\Activate.ps1
```

After activation, your terminal prompt will change to show `(.venv)` at the start:

```
(.venv) PS C:\Users\Meshell\Desktop\FastHTML\PhishingDetector>
```

> **PowerShell Execution Policy Error?** If you see `cannot be loaded because running scripts is disabled`, run this command first (only once):
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then try activating again.

---

### Step 5 — Install Dependencies

With the virtual environment active, install all required packages from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

This will download and install all the libraries listed in the file. It may take 1–3 minutes depending on your internet speed. You should see a stream of `Successfully installed ...` messages.

#### What Gets Installed

| Package | Version Required | What It Does |
|---------|-----------------|-------------|
| `python-fasthtml` | ≥ 0.4.0 | Web framework |
| `faststrap` | ≥ 0.1.0 | Bootstrap 5 UI components |
| `uvicorn` | ≥ 0.27.0 | ASGI web server |
| `scikit-learn` | ≥ 1.5.0 | Machine learning library |
| `pandas` | ≥ 2.0.0 | Data manipulation |
| `numpy` | ≥ 1.24.0 | Numerical arrays |
| `joblib` | ≥ 1.4.0 | Model serialisation |
| `requests` | ≥ 2.31.0 | HTTP downloads |
| `pytest` | ≥ 8.0.0 | Test runner |
| `python-dotenv` | ≥ 1.0.0 | Environment variables |

---

### Step 6 — Verify the Dataset

The pre-trained models are already included in `models/`. The dataset CSV should also be present:

```powershell
ls data\
# Should show: phishing_dataset.csv, Training Dataset.arff, convert_arff.py
```

If `phishing_dataset.csv` is missing, you can download it by running:

```powershell
python data\convert_arff.py
```

Or it will be downloaded automatically when you run training (Step 7).

---

## 14. How to Train the Models

> **Note:** The `models/` directory already contains pre-trained models. You only need to re-train if you want to experiment with different parameters or if the model files are missing.

With the virtual environment active, run:

```powershell
python src\train.py
```

You will see output like this:

```
Using existing dataset: data\phishing_dataset.csv (11055 instances)
Dataset loaded: 11055 instances, 30 features
Label distribution: {1: 6157, -1: 4898}

Split: train=7738, val=1658, test=1659

Tuning Random Forest (5-fold CV)...
  Best params: {'max_depth': 20, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}

Tuning SVM (5-fold CV)...
  Best params: {'C': 10.0, 'gamma': 'scale', 'kernel': 'rbf'}

Training final models on train+validation data...

==================================================
Random Forest Performance (Test Set):
  accuracy: 0.9789
  precision: 0.9795
  recall: 0.9827
  f1_score: 0.9811
  confusion_matrix: [[716, 19], [16, 908]]

SVM Performance (Test Set):
  accuracy: 0.9717
  precision: 0.9730
  recall: 0.9762
  f1_score: 0.9746
  confusion_matrix: [[710, 25], [22, 902]]

==================================================
Best model: RF (F1=0.9811)
Models saved to: C:\...\models
Results saved to: C:\...\models\model_results.json
```

> ⚠️ **Training time:** Hyperparameter tuning (GridSearchCV) can take **15–45 minutes** depending on your machine because it evaluates many parameter combinations. The SVM tuning is particularly slow. If you just want a quick test, skip the tuning by editing `train.py` to use default parameters directly.

After training completes, the following files will be updated in `models/`:
- `phishing_model.joblib` — The best model (RF)
- `phishing_model_rf.joblib` — Random Forest model
- `phishing_model_svm.joblib` — SVM model
- `model_results.json` — All metrics as JSON

---

## 15. How to Run the Application

Make sure your virtual environment is active (you should see `(.venv)` in your prompt), then:

```powershell
python run.py
```

You will see:

```
INFO:     Started server process [XXXX]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8085 (Press CTRL+C to quit)
```

Now open your browser and go to:

```
http://127.0.0.1:8085
```

The PhishGuard application will load instantly.

### To Stop the Server

Press `Ctrl + C` in the terminal.

### Reload Mode

The server runs with `reload=True`, which means if you edit any Python source file, the server automatically restarts and picks up the changes — no need to manually stop and restart.

### Running on a Different Port

If port 8085 is already in use, edit `run.py`:

```python
uvicorn.run("src.app:app", host="127.0.0.1", port=8086, reload=True)  # change to 8086
```

---

## 16. How to Use the Application

Once the app is running and you've opened `http://127.0.0.1:8085` in your browser:

### Scanning a URL

1. You will see a URL input field with a placeholder: `https://example.com/login`
2. **Paste or type any URL** you want to analyse
3. Click the **"Scan URL"** button (or press Enter)
4. A spinner appears for a brief moment while the server processes the URL
5. A **result card** appears below the form:
   - 🟢 **Green card** with "LEGITIMATE" badge = the URL appears safe
   - 🔴 **Red card** with "PHISHING" badge = the URL shows phishing indicators
6. The confidence percentage (e.g. `97.3% confidence`) tells you how certain the model is

### Example URLs to Try

| URL to Test | Expected Result | Why |
|-------------|----------------|-----|
| `https://www.google.com` | ✅ LEGITIMATE | HTTPS, well-known domain, no suspicious features |
| `https://github.com` | ✅ LEGITIMATE | HTTPS, trusted domain |
| `http://192.168.1.1/login` | ❌ PHISHING | IP as hostname, HTTP only, suspicious keyword |
| `http://secure-login.xyz/verify/account` | ❌ PHISHING | Suspicious TLD + multiple phishing keywords |
| `https://bit.ly/abc123` | ❌ PHISHING | URL shortener detected |
| `http://paypal.com.secure-account.tk/login` | ❌ PHISHING | Multiple red flags: brand name in URL, suspicious TLD, phishing keyword |
| `http://user@phishing-site.com/login` | ❌ PHISHING | `@` symbol present (redirect trick) |

### Reading the Model Performance Section

Scroll down below the scan form to see the **Model Performance Comparison** table. This shows the actual evaluation metrics from the training run for both models side by side. Below the table are four stat cards showing:

- **Dataset:** 11055 — total instances the models were trained/evaluated on
- **Features:** 30 — features extracted from each URL
- **Best Model:** RF — Random Forest won the comparison
- **Split:** 70/15/15 — the train/validation/test split ratio

### Reading the Feature Extraction Pipeline Section

Scroll further to see six cards explaining the six categories of features the system uses:

1. **URL Structure** — Length, IP address, @ symbols, subdomain depth, port numbers
2. **Redirect Patterns** — Double-slash redirects, abnormal URL structures
3. **Domain Analysis** — TLD reputation, domain length, DNS resolution
4. **Keyword Detection** — Credential harvesting terms, phishing bait words, brand impersonation
5. **Encoding Signals** — Percent-encoding density, query parameter counts
6. **Threat Indicators** — URL shorteners, email-in-URL, JavaScript event handlers

---

## 17. Running Tests

The project includes a suite of **18 automated unit tests** that verify the feature extraction logic. These tests run independently of the web app and do not require the models to be loaded.

```powershell
python -m pytest tests/ -v
```

Expected output:

```
========================== test session starts ==========================
collected 18 items

tests/test_features.py::TestExtractFeatures::test_empty_url_returns_zeros PASSED
tests/test_features.py::TestExtractFeatures::test_legitimate_url_returns_30_features PASSED
tests/test_features.py::TestExtractFeatures::test_legitimate_url_has_negative_ip_feature PASSED
tests/test_features.py::TestExtractFeatures::test_phishing_url_has_at_symbol PASSED
tests/test_features.py::TestExtractFeatures::test_ip_address_detected PASSED
tests/test_features.py::TestExtractFeatures::test_long_url_flagged PASSED
tests/test_features.py::TestExtractFeatures::test_multiple_subdomains PASSED
tests/test_features.py::TestExtractFeatures::test_https_scheme PASSED
tests/test_features.py::TestExtractFeatures::test_http_scheme PASSED
tests/test_features.py::TestExtractFeatures::test_suspicious_keywords PASSED
tests/test_features.py::TestExtractFeatures::test_phishing_words PASSED
tests/test_features.py::TestExtractFeatures::test_port_in_url PASSED
tests/test_features.py::TestExtractFeatures::test_no_port_in_url PASSED
tests/test_features.py::TestExtractFeatures::test_email_in_url PASSED
tests/test_features.py::TestExtractFeatures::test_suspicious_tld PASSED
tests/test_features.py::TestExtractFeatures::test_short_domain PASSED
tests/test_features.py::TestExtractFeatures::test_malformed_url_returns_30 PASSED
tests/test_features.py::TestExtractFeatures::test_feature_values_are_valid PASSED

========================== 18 passed in X.XXs ==========================
```

### What Each Test Verifies

| Test | URL Used | Feature Checked | Expected |
|------|----------|----------------|---------|
| `test_empty_url_returns_zeros` | `""` | All 30 | All zeros |
| `test_legitimate_url_returns_30_features` | `https://www.google.com` | Array length | 30 items |
| `test_legitimate_url_has_negative_ip_feature` | `https://www.google.com` | Feature 1 (IP) | `1` (no IP = legitimate) |
| `test_phishing_url_has_at_symbol` | `http://user@phishing-site.com/login` | Feature 2 (@) | `1` |
| `test_ip_address_detected` | `http://192.168.1.1/login` | Feature 13 + 1 | `1`, `-1` |
| `test_long_url_flagged` | 107-char URL | Features 0 + 14 | `1`, `1` |
| `test_multiple_subdomains` | `sub1.sub2.sub3.example.com` | Feature 3 | `1` |
| `test_https_scheme` | `https://www.example.com` | Feature 15 | `-1` (safe) |
| `test_http_scheme` | `http://www.example.com` | Feature 15 | `1` (insecure) |
| `test_suspicious_keywords` | URL with `/login/verify/account` | Feature 16 | `1` |
| `test_phishing_words` | URL with `/free/prize/winner` | Feature 17 | `1` |
| `test_port_in_url` | `http://example.com:8080/page` | Feature 6 | `1` |
| `test_no_port_in_url` | `http://example.com/page` | Feature 6 | `-1` |
| `test_email_in_url` | `http://user@example.com` | Feature 9 | `1` |
| `test_suspicious_tld` | `http://phishing-site.tk/login` | Feature 22 | `1` |
| `test_short_domain` | `http://ab.xyz/login` | Feature 11 | `1` |
| `test_malformed_url_returns_30` | `"not a url at all"` | Array length | 30 items |
| `test_feature_values_are_valid` | Multiple URLs | All features | Each in `{-1, 0, 1}` |

---

## 18. File-by-File Code Reference

### `run.py` — Application Entry Point

```python
uvicorn.run("src.app:app", host="127.0.0.1", port=8085, reload=True)
```

This is the only file you ever need to run directly. It tells Uvicorn to serve the `app` object from the `src.app` module on port 8085. The `reload=True` flag enables automatic reloading on code changes.

---

### `src/app.py` — Web Application

The main application file. Key components:

- **`theme`** — Defines the colour palette passed to Bootstrap via `create_theme()`
- **`_load_classifier()`** — Called once at startup; loads the model from disk into `_model`
- **`classify_url(url)`** — The classification logic: calls `extract_features()`, runs `_model.predict()`, optionally gets confidence from `predict_proba()`
- **`_navbar()`**, **`_hero_section()`**, **`_scan_form()`**, etc. — UI component functions that return FastHTML objects
- **`home()` route** — Assembles all components into the full page
- **`classify()` route** — Receives POST from the form and returns only the result card HTML fragment (HTMX replaces just that part of the page)

---

### `src/feature_extraction.py` — URL Feature Extractor

- **`extract_features(url: str) -> np.ndarray`** — Main function. Parses the URL and computes all 30 features. Returns a NumPy array of shape `(30,)`.
- **`extract_features_df(url, feature_names)`** — Wrapper that returns a pandas DataFrame instead (useful for models that need column names).
- **`FEATURE_NAMES`** — A list of 30 canonical feature name strings matching the UCI dataset columns.
- **`_has_ip_in_hostname(hostname)`**, **`_count_subdomains(hostname)`**, etc. — Private helper functions.

---

### `src/model_training.py` — ML Utilities

A library of reusable functions:

| Function | Purpose |
|----------|---------|
| `load_dataset(path)` | Reads the CSV, auto-detects label column, returns `(X, y)` |
| `prepare_data(X, y)` | Stratified 70/15/15 split, returns 6 DataFrames |
| `tune_random_forest(X_train, y_train)` | GridSearchCV for RF, returns best params dict |
| `tune_svm(X_train, y_train)` | GridSearchCV for SVM, returns best params dict |
| `train_random_forest(X, y, params)` | Trains and returns an RF classifier |
| `train_svm(X, y, params)` | Trains and returns an SVM classifier |
| `evaluate_model(model, X_test, y_test)` | Returns dict with accuracy, precision, recall, F1, confusion matrix |
| `cross_validate_model(model, X, y, cv)` | Returns mean/std cross-validation accuracy |
| `save_model(model, path, feature_names)` | Saves model + optional feature names with joblib |
| `load_model(path)` | Loads model, returns `(model, feature_names)` tuple |
| `save_results(results, path)` | Saves metrics dict to JSON |
| `load_results(path)` | Loads metrics dict from JSON |

---

### `src/train.py` — Training Pipeline

Orchestrates the full training workflow by calling functions from `model_training.py` and `generate_data.py` in sequence. Run this file directly when you want to (re)train the models.

---

### `src/generate_data.py` — Dataset Downloader

- **`download_dataset(dataset_path, force)`** — Downloads the UCI phishing dataset. Checks if a valid file already exists (≥5000 rows) before downloading. Tries the UCI URL first, then a GitHub mirror. Raises `RuntimeError` with helpful instructions if both fail.

---

### `data/convert_arff.py` — ARFF to CSV Converter

A one-time utility script. It reads the original Weka ARFF file (`Training Dataset.arff`), extracts column names from `@attribute` declarations, and writes all data rows to `phishing_dataset.csv`. You do not need to run this unless you want to start fresh from the raw ARFF file.

---

### `tests/test_features.py` — Unit Tests

18 unit tests organised in the `TestExtractFeatures` class using pytest. Each test imports `extract_features` directly and verifies the returned array values for specific input URLs.

---

### `assets/css/` — Stylesheet Architecture

The CSS is split into modular partials following a BEM-inspired naming convention (`phish-` prefix):

| File | Responsibility |
|------|---------------|
| `custom.css` | `@import` entry point — imports all other partials |
| `_brand.css` | CSS custom properties (all colours, spacing, border radii) |
| `_layout.css` | Body background gradient, mesh overlay, section padding |
| `_surfaces.css` | Card styles, navbar glass effect, result card states (safe/danger) |
| `_interactions.css` | Hover transitions, button states, badge colours |
| `_typography.css` | Heading sizes, label styling, body copy styles |

---

## 19. Common Errors and Fixes

### `ModuleNotFoundError: No module named 'faststrap'`

**Cause:** Virtual environment is not activated, or `pip install -r requirements.txt` was not run.

**Fix:**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### `Model not loaded. Please train the model first.`

**Cause:** The `models/phishing_model.joblib` file is missing.

**Fix:** Train the model first:
```powershell
python src\train.py
```

---

### `Address already in use` on port 8085

**Cause:** Another process is using port 8085 (possibly a previously crashed server instance).

**Fix:** Either kill the process using that port, or change the port in `run.py`:
```python
uvicorn.run("src.app:app", host="127.0.0.1", port=8086, reload=True)
```

---

### `RuntimeError: Could not download the dataset automatically`

**Cause:** No internet connection or the UCI repository is temporarily unavailable.

**Fix:** Download the dataset manually from:
```
https://archive.ics.uci.edu/ml/datasets/phishing+websites
```
Save it as `data/phishing_dataset.csv` in the project folder.

---

### `cannot be loaded because running scripts is disabled on this system`

**Cause:** PowerShell execution policy prevents running `.ps1` scripts.

**Fix (one time only):**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

### `python` not recognised in terminal

**Cause:** Python was not added to PATH during installation.

**Fix:** Reinstall Python from python.org and check "Add Python to PATH" on the first installer screen. Alternatively, try `py` instead of `python`:
```powershell
py --version
py -m venv .venv
```

---

### Training takes too long

**Cause:** GridSearchCV tests many parameter combinations with 5-fold CV, which is computationally expensive.

**Note:** The `n_jobs=-1` parameter in GridSearchCV uses all available CPU cores, which helps. If it's still too slow, reduce the parameter grid in `src/model_training.py` — for example, test only 2 values of each parameter instead of 3–4.

---

## 20. Project Methodology

This project was developed following the **Waterfall methodology**, a sequential software development approach with distinct, non-overlapping phases:

```
Phase 1: Requirements Analysis
  ├── Identified phishing URL characteristics
  ├── Reviewed literature on ML-based phishing detection
  └── Selected UCI dataset and feature set

Phase 2: System Design
  ├── Designed the 30-feature extraction schema
  ├── Chose Random Forest and SVM as classifiers
  └── Planned the FastHTML web architecture

Phase 3: Implementation
  ├── Built feature_extraction.py
  ├── Built model_training.py and train.py
  ├── Built the FastHTML web application
  └── Wrote unit tests

Phase 4: Testing & Evaluation
  ├── Ran hyperparameter tuning (GridSearchCV)
  ├── Evaluated on held-out test set
  └── Ran pytest unit test suite

Phase 5: Deployment & Documentation
  ├── Packaged pre-trained models in models/
  ├── Wrote project documentation (this README)
  └── Prepared thesis chapters (docs/)
```

---

## 21. Limitations and Future Work

### Current Limitations

1. **URL-only analysis** — The system analyses only the URL string, not the actual page content, visual design, or HTML source code. A sophisticated phishing page with a clean URL would not be detected.
2. **Static feature set** — The 30 hand-crafted features may not capture new phishing techniques that evolve after the training data was collected.
3. **Dataset age** — The UCI dataset was collected in 2015. Modern phishing patterns differ in subtle ways.
4. **DNS lookup latency** — Feature 12 (DNS resolution) makes a real network call, which adds 50–200ms for each URL scan.
5. **Binary classification only** — The system classifies as either legitimate or phishing. It does not distinguish between phishing subtypes (banking fraud, malware delivery, credential harvesting).
6. **No real-time model updates** — The model is static; it does not learn from new examples after deployment.

### Suggested Future Enhancements

1. **Deep Learning** — Train a character-level CNN or LSTM to learn URL features automatically without manual feature engineering
2. **Content-Based Analysis** — Fetch and analyse the HTML source, visual layout, and embedded resources of the page
3. **Real-Time Threat Intelligence** — Integrate with Google Safe Browsing API, PhishTank, or OpenPhish for live blacklist lookups
4. **Browser Extension** — Package the classifier as a Chrome/Firefox extension that checks every link before the user clicks
5. **Explainability (SHAP/LIME)** — Show users exactly which features contributed to the phishing verdict
6. **Incremental Learning** — Implement online learning so the model updates with newly discovered phishing URLs
7. **Ensemble Stacking** — Combine RF, SVM, and a neural network using stacking for improved robustness
8. **Multi-Language URLs** — Handle internationalised domain names (IDN/punycode) which are used in homograph attacks

---

## 22. References

- Mohammad, R. M., Thabtah, F., & McCluskey, L. (2015). *Phishing Websites Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
- FastHTML Documentation: https://fastht.ml/
- scikit-learn Documentation: https://scikit-learn.org/stable/
- HTMX Documentation: https://htmx.org/docs/

---

## Quick Command Reference

```powershell
# 1. Navigate to project
cd C:\Users\Meshell\Desktop\FastHTML\PhishingDetector

# 2. Activate virtual environment (every new terminal session)
.venv\Scripts\Activate.ps1

# 3. Install dependencies (first time only)
pip install -r requirements.txt

# 4. Train models (first time or to retrain)
python src\train.py

# 5. Run the web application
python run.py
# Then open: http://127.0.0.1:8085

# 6. Run unit tests
python -m pytest tests\ -v

# 7. Run a single test file
python -m pytest tests\test_features.py -v

# 8. Deactivate virtual environment when done
deactivate
```

---

*PhishGuard — Final Year Project | Machine Learning Phishing Detection*  
*Built with Faststrap + FastHTML | Trained on UCI Phishing Websites Dataset (Mohammad et al., 2015)*