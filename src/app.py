"""Phishing URL Detection System — Faststrap + FastHTML frontend.

A polished single-page web application for classifying URLs as phishing
or legitimate using trained machine learning models.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fasthtml.common import *

from faststrap import (
    Alert,
    Badge,
    Button,
    Card,
    Container,
    Col,
    Fx,
    FormGroup,
    Icon,
    Input,
    NavbarModern,
    Row,
    Spinner,
    StatCard,
    add_bootstrap,
    create_theme,
    mount_assets,
)

# Resolve src directory for imports
_src_dir = Path(__file__).parent
import sys

sys.path.insert(0, str(_src_dir))

from feature_extraction import extract_features, FEATURE_NAMES
from model_training import load_model, load_results

# ---------------------------------------------------------------------------
# Theme & App Setup
# ---------------------------------------------------------------------------

theme = create_theme(
    primary="#0d6efd",
    secondary="#6c757d",
    success="#198754",
    danger="#dc3545",
    info="#0dcaf0",
    warning="#ffc107",
    light="#f8f9fa",
    dark="#0a1628",
)

app = FastHTML(hdrs=[])
add_bootstrap(app, theme=theme, mode="dark")
_assets_dir = Path(__file__).parent.parent / "assets"
mount_assets(app, str(_assets_dir))
app.hdrs.append(Link(rel="stylesheet", href="/assets/css/custom.css"))

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

_model = None
_feature_names = None
_model_results = None


def _load_classifier():
    global _model, _feature_names, _model_results
    models_dir = Path(__file__).parent.parent / "models"

    model_path = models_dir / "phishing_model.joblib"
    if model_path.exists():
        _model, _feature_names = load_model(model_path)

    results_path = models_dir / "model_results.json"
    if results_path.exists():
        _model_results = load_results(results_path)


_load_classifier()


# ---------------------------------------------------------------------------
# Classification Logic
# ---------------------------------------------------------------------------


def classify_url(url: str) -> dict:
    """Classify a URL and return prediction details."""
    if _model is None:
        return {"error": "Model not loaded. Please train the model first."}
    if not url or not url.strip():
        return {"error": "Please enter a URL to classify."}

    url = url.strip()
    features = np.array(extract_features(url)).reshape(1, -1)
    prediction = _model.predict(features)[0]

    confidence = None
    if hasattr(_model, "predict_proba"):
        cols = _feature_names if _feature_names is not None else FEATURE_NAMES
        df = pd.DataFrame(features, columns=cols)
        proba = _model.predict_proba(df)[0]
        confidence = float(max(proba))

    return {
        "url": url,
        "label": "LEGITIMATE" if prediction == 1 else "PHISHING",
        "confidence": confidence,
        "prediction": int(prediction),
    }


# ---------------------------------------------------------------------------
# Page Components
# ---------------------------------------------------------------------------


def _navbar():
    return Div(
        Container(
            Div(
                Div(
                    Span(Icon("shield-check"), cls="phish-brand-mark me-2"),
                    Strong("PhishGuard", cls="fs-5"),
                    cls="d-flex align-items-center",
                ),
                Div(
                    Span("ML-Powered URL Analysis", cls="phish-label d-none d-md-inline"),
                    cls="d-flex align-items-center gap-3",
                ),
                cls="d-flex justify-content-between align-items-center py-2",
            ),
        ),
        cls="phish-nav-wrap",
    )


def _hero_section():
    return Div(
        Container(
            Div(
                H1(
                    "Detect Phishing URLs",
                    cls="phish-hero-title mb-3",
                ),
                P(
                    "Enter a URL to analyse it against 30 structural and lexical features "
                    "using a trained Random Forest classifier.",
                    cls="phish-body-copy mb-4",
                ),
                cls="text-center",
            ),
            cls="phish-section",
        ),
        cls="position-relative",
        style="z-index: 1;",
    )


def _scan_form():
    return Div(
        Card(
            Form(
                FormGroup(
                    Input(
                        "url",
                        input_type="url",
                        placeholder="https://example.com/login",
                        required=True,
                        cls="form-control",
                    ),
                    label="URL to Analyse",
                    help_text="Paste any URL — the system will extract 30 features and classify it.",
                ),
                Div(
                    Button(
                        Span(Icon("shield-check"), " Scan URL", cls="d-flex align-items-center gap-2"),
                        type="submit",
                        variant="primary",
                        cls="phish-btn-primary w-100",
                    ),
                    cls="mt-3",
                ),
                hx_post="/classify",
                hx_target="#result-area",
                hx_swap="innerHTML",
                hx_indicator="#scan-spinner",
                cls="phish-stack-md",
            ),
            cls="phish-card p-4",
        ),
        Div(
            Spinner(cls="spinner-border spinner-border-sm me-2"),
            "Analysing URL...",
            id="scan-spinner",
            cls="htmx-indicator text-muted mt-3",
        ),
        id="scan-form-shell",
    )


def _empty_state():
    return Div(
        Div(
            Icon("search", cls="fs-1 text-muted mb-3"),
            P("Enter a URL above to begin analysis.", cls="phish-body-copy mb-0"),
            cls="text-center py-4",
        ),
        cls="phish-card phish-result-card p-4",
    )


def _result_card(result: dict):
    if "error" in result:
        return Card(
            Alert(result["error"], variant="warning"),
            cls="phish-card phish-result-card p-4",
        )

    is_safe = result["label"] == "LEGITIMATE"
    badge_cls = "badge-safe" if is_safe else "badge-danger"
    card_cls = "safe" if is_safe else "danger"
    icon_name = "check-circle-fill" if is_safe else "exclamation-triangle-fill"
    icon_color = "text-success" if is_safe else "text-danger"

    confidence_text = ""
    if result.get("confidence"):
        confidence_text = f" ({result['confidence']:.1%} confidence)"

    return Div(
        Div(
            Div(
                Icon(icon_name, cls=f"fs-2 {icon_color} me-3"),
                Div(
                    Span(result["label"], cls=f"{badge_cls} me-2"),
                    Small(confidence_text, cls="text-muted"),
                ),
                cls="d-flex align-items-center",
            ),
            P(
                result["url"],
                cls="text-muted small mt-2 mb-0 text-break",
            ),
            cls="d-flex flex-column",
        ),
        cls=f"phish-card phish-result-card {card_cls} p-4",
    )


def _metrics_section():
    if _model_results is None:
        return Div(
            Card(
                P("No model results available. Train the model to see metrics.", cls="text-muted mb-0"),
                cls="phish-card p-4",
            ),
        )

    rf = _model_results.get("random_forest", {}).get("metrics", {})
    svm = _model_results.get("svm", {}).get("metrics", {})
    best = _model_results.get("best_model", "rf").upper()

    def _metric_row(label, rf_val, svm_val):
        rf_display = f"{rf_val:.4f}" if isinstance(rf_val, float) else str(rf_val)
        svm_display = f"{svm_val:.4f}" if isinstance(svm_val, float) else str(svm_val)
        return Row(
            Col(P(label, cls="phish-label mb-0"), cls="col-4"),
            Col(P(rf_display, cls="mb-0 fw-semibold text-center"), cls="col-4"),
            Col(P(svm_display, cls="mb-0 fw-semibold text-center"), cls="col-4"),
            cls="align-items-center py-2 border-bottom",
            style=f"border-color: var(--phish-border) !important;",
        )

    return Div(
        Div(
            H3("Model Performance Comparison", cls="phish-section-title mb-1"),
            P(
                f"Evaluated on held-out test set ({_model_results.get('dataset_size', 'N/A')} instances, "
                f"30 features). Best model: {best}.",
                cls="phish-body-copy mb-4",
            ),
        ),
        Card(
            Row(
                Col(P("Metric", cls="phish-label mb-0"), cls="col-4"),
                Col(P("Random Forest", cls="phish-label mb-0 text-center"), cls="col-4"),
                Col(P("SVM", cls="phish-label mb-0 text-center"), cls="col-4"),
                cls="align-items-center pb-2 mb-2 border-bottom",
                style=f"border-color: var(--phish-border) !important;",
            ),
            _metric_row("Accuracy", rf.get("accuracy"), svm.get("accuracy")),
            _metric_row("Precision", rf.get("precision"), svm.get("precision")),
            _metric_row("Recall", rf.get("recall"), svm.get("recall")),
            _metric_row("F1-Score", rf.get("f1_score"), svm.get("f1_score")),
            cls="phish-card p-4",
        ),
        Div(
            Row(
                Col(
                    StatCard(
                        "Dataset",
                        str(_model_results.get("dataset_size", "N/A")),
                        subtitle="instances",
                    ),
                    cls="col-6 col-md-3",
                ),
                Col(
                    StatCard(
                        "Features",
                        str(_model_results.get("feature_count", 30)),
                        subtitle="extracted per URL",
                    ),
                    cls="col-6 col-md-3",
                ),
                Col(
                    StatCard(
                        "Best Model",
                        best,
                        subtitle="by F1-score",
                    ),
                    cls="col-6 col-md-3",
                ),
                Col(
                    StatCard(
                        "Split",
                        "70/15/15",
                        subtitle="train/val/test",
                    ),
                    cls="col-6 col-md-3",
                ),
                cols=1,
                cols_md=4,
                g=3,
            ),
            cls="mt-4",
        ),
    )


def _features_section():
    features_info = [
        ("shield-exclamation", "URL Structure", "Length, IP address presence, @ symbols, subdomain depth, port numbers."),
        ("link-45deg", "Redirect Patterns", "Double-slash redirects, abnormal URL structures, scheme inconsistencies."),
        ("globe", "Domain Analysis", "TLD reputation, domain length, DNS resolution, suspicious extensions."),
        ("exclamation-diamond", "Keyword Detection", "Credential harvesting terms, phishing-indicative words, brand impersonation."),
        ("code-slash", "Encoding Signals", "Percent-encoding density, query parameter count, encoded event handlers."),
        ("bug", "Threat Indicators", "URL shorteners, email-in-URL, status bar manipulation, right-click blocking."),
    ]

    def _feature_card(icon, title, desc):
        return Div(
            Div(
                Icon(icon, cls="fs-4"),
                cls="phish-stat-pill d-inline-flex align-items-center justify-content-center mb-3",
                style="width: 3rem; height: 3rem; border-radius: 0.75rem;",
            ),
            H4(title, cls="fw-bold mb-2", style="font-size: 1rem;"),
            P(desc, cls="phish-body-copy mb-0 small"),
            cls="phish-card p-3 h-100",
        )

    return Div(
        Div(
            H3("Feature Extraction Pipeline", cls="phish-section-title mb-1"),
            P("30 structural and lexical features extracted from each URL for classification.", cls="phish-body-copy mb-4"),
        ),
        Row(
            *[_feature_card(icon, title, desc) for icon, title, desc in features_info],
            cols=1,
            cols_md=2,
            cols_lg=3,
            g=3,
        ),
    )


def _footer():
    return Div(
        Container(
            Div(
                P(
                    "PhishGuard — Final Year Project | Machine Learning Phishing Detection",
                    cls="text-muted small mb-0",
                ),
                P(
                    "Built with Faststrap + FastHTML | Trained on UCI Phishing Websites Dataset",
                    cls="text-muted small mb-0",
                ),
                cls="d-flex flex-column flex-md-row justify-content-between align-items-center py-3",
            ),
        ),
        cls="border-top mt-5",
        style="border-color: var(--phish-border) !important;",
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def home():
    return (
        Title("PhishGuard — ML Phishing URL Detector"),
        Body(
            Div(
                Div(cls="mesh-overlay"),
                _navbar(),
                _hero_section(),
                Container(
                    Div(
                        Row(
                            Col(_scan_form(), cls="col-lg-8 mx-auto"),
                        ),
                        Div(id="result-area"),
                        cls="phish-stack-md",
                    ),
                    Div(
                        _metrics_section(),
                        cls="mt-5",
                    ),
                    Div(
                        _features_section(),
                        cls="mt-5",
                    ),
                    _footer(),
                    cls="phish-section position-relative",
                    style="z-index: 1;",
                ),
                cls="phish-shell",
            ),
        ),
    )


@app.post("/classify")
async def classify(request):
    form = await request.form()
    url = form.get("url", "")
    result = classify_url(str(url))
    return _result_card(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8085, reload=True)