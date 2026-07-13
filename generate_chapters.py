"""Generate Chapter 4 and 5 as a .docx file, matching the style of Chapters 1-3."""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
SCREENSHOTS_DIR = PROJECT_ROOT
doc = Document()

# Default font
style = doc.styles["Normal"]
font = style.font
font.name = "Times New Roman"
font.size = Pt(12)

# Heading styles
for level in [1, 2]:
    h = doc.styles[f"Heading {level}"]
    h.font.name = "Times New Roman"
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.font.bold = True

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def add_para(text, style="Normal", bold=False, italic=False, alignment=None):
    p = doc.add_paragraph(text, style=style)
    if bold:
        p.runs[0].bold = True
    if italic:
        p.runs[0].italic = True
    if alignment:
        p.alignment = alignment
    return p


def add_image(filename, width_inches=6.0, caption=None):
    path = SCREENSHOTS_DIR / filename
    if path.exists():
        doc.add_picture(str(path), width=Inches(width_inches))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            p = doc.add_paragraph(caption, style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.runs[0].italic = True
            p.runs[0].font.size = Pt(10)
    else:
        add_para(f"[Image not found: {filename}]", italic=True)


# ===========================================================================
# CHAPTER FOUR
# ===========================================================================
add_para("CHAPTER FOUR", style="Heading 1")
add_para("SYSTEM IMPLEMENTATION AND RESULTS", style="Heading 1")

# --- 4.1 ---
add_para("4.1 INTRODUCTION", style="Heading 2")
add_para(
    "This chapter presents the implementation of the phishing detection system described in Chapter Three. "
    "It covers the development environment, the feature extraction module, model training and tuning, "
    "experimental results, and the web-based user interface. The chapter concludes with a discussion of "
    "the findings and their implications for the objectives stated in Chapter One."
)

# --- 4.2 ---
add_para("4.2 IMPLEMENTATION ENVIRONMENT", style="Heading 2")
add_para(
    "The system was developed on a standard personal computer running Windows 24H2. Python 3.11 was used as "
    "the primary programming language, with the following libraries supporting the implementation:"
)

libs = [
    "pandas and NumPy for data manipulation and numerical computation.",
    "scikit-learn for model training, hyperparameter tuning, and evaluation.",
    "joblib for model persistence and loading.",
    "Faststrap and FastHTML for the web-based user interface.",
    "HTMX for server-driven interactivity without full page reloads.",
    "Uvicorn as the ASGI server for serving the application.",
]
for lib in libs:
    doc.add_paragraph(lib, style="List Bullet")

add_para(
    "Development was carried out using Visual Studio Code. No specialised hardware acceleration or cloud "
    "infrastructure was required, keeping the system accessible and reproducible in a typical academic setting."
)

# --- 4.3 ---
add_para("4.3 DATASET DESCRIPTION", style="Heading 2")
add_para(
    "The dataset used for training and evaluation is the Phishing Websites Dataset from the UCI Machine "
    "Learning Repository, introduced by Mohammad, Thabtah, and McCluskey (2015). It contains 11,055 instances, "
    "each represented by 30 features and a binary label indicating whether the URL is phishing (-1) or legitimate (1)."
)

add_para(
    "The label distribution across the dataset is 6,157 legitimate URLs (55.7%) and 4,898 phishing URLs (44.3%). "
    "This slight imbalance is typical of real-world phishing datasets and was addressed through stratified sampling "
    "during the data split to ensure proportional representation in each subset."
)

add_para(
    "The dataset was divided into three subsets: 70% for training (7,738 instances), 15% for validation "
    "(1,658 instances), and 15% for testing (1,659 instances). The test set was reserved exclusively for final "
    "evaluation to provide an unbiased measure of generalisation performance."
)

add_image("training_output.png", width_inches=5.5, caption="Figure 4.1: Training pipeline output showing dataset loading, hyperparameter tuning, and model evaluation results.")

# --- 4.4 ---
add_para("4.4 FEATURE EXTRACTION MODULE", style="Heading 2")
add_para(
    "The feature extraction module is responsible for converting a raw URL into a 30-element numerical vector "
    "that the trained model can process. Each feature is encoded as -1, 0, or 1, consistent with the encoding "
    "scheme used in the UCI dataset."
)

add_para(
    "The 30 features span five broad categories: URL structure (length, IP address presence, @ symbol usage, "
    "subdomain depth), redirect patterns (double-slash redirects, abnormal URL structures), domain analysis "
    "(TLD reputation, DNS resolution, domain length), keyword detection (credential-harvesting terms, "
    "phishing-indicative words, brand impersonation), and threat indicators (URL shorteners, email-in-URL, "
    "status bar manipulation, right-click blocking)."
)

add_para(
    "During system runtime, when a user submits a URL for classification, the feature extraction module parses "
    "the URL using Python's urllib.parse module, applies regular expression patterns for structural checks, "
    "and performs DNS resolution where required. The resulting feature vector is then passed to the loaded "
    "classifier for prediction. This process typically completes within a fraction of a second on standard hardware."
)

# --- 4.5 ---
add_para("4.5 MODEL TRAINING AND HYPERPARAMETER TUNING", style="Heading 2")
add_para(
    "Two classification algorithms were trained and compared: Random Forest and Support Vector Machine (SVM). "
    "Random Forest was selected as the primary algorithm based on the literature review in Chapter Two, which "
    "consistently reported strong performance on tabular URL feature data. SVM was included as a comparative "
    "baseline to demonstrate that the results are not specific to a single algorithm."
)

add_para(
    "Both models underwent hyperparameter tuning using GridSearchCV with five-fold cross-validation on the "
    "training data. For Random Forest, the parameter grid included n_estimators (50, 100, 200), max_depth "
    "(None, 10, 20, 30), min_samples_split (2, 5, 10), and min_samples_leaf (1, 2, 4). For SVM, the grid "
    "covered C (0.1, 1.0, 10.0), kernel (rbf, linear), and gamma (scale, auto)."
)

add_para(
    "The best parameters identified through cross-validation were: Random Forest with n_estimators=200, "
    "max_depth=20, min_samples_split=2, and min_samples_leaf=1; and SVM with C=10.0, kernel=rbf, and "
    "gamma=scale. These tuned models were then retrained on the combined training and validation data before "
    "final evaluation on the held-out test set."
)

# --- 4.6 ---
add_para("4.6 EXPERIMENTAL RESULTS", style="Heading 2")
add_para(
    "The performance of both models was evaluated on the 1,659-instance test set using accuracy, precision, "
    "recall, F1-score, and confusion matrix analysis. The results are summarised in Table 4.1."
)

add_para("Table 4.1: Model Performance Comparison on Test Set", bold=True, alignment=WD_ALIGN_PARAGRAPH.CENTER)

# Create table
table = doc.add_table(rows=5, cols=3)
table.style = "Table Grid"

headers = ["Metric", "Random Forest", "SVM"]
for i, h in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = h
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.bold = True

data = [
    ["Accuracy", "0.9789", "0.9717"],
    ["Precision", "0.9795", "0.9730"],
    ["Recall", "0.9827", "0.9762"],
    ["F1-Score", "0.9811", "0.9746"],
]
for row_idx, row_data in enumerate(data):
    for col_idx, val in enumerate(row_data):
        table.rows[row_idx + 1].cells[col_idx].text = val

add_para("")  # spacing

add_para(
    "Random Forest achieved an accuracy of 97.89%, with precision of 97.95% and recall of 98.27%. "
    "The F1-score of 0.9811 indicates a strong balance between precision and recall. SVM performed slightly "
    "lower across all metrics, with an accuracy of 97.17% and F1-score of 0.9746."
)

add_para(
    "The confusion matrix for Random Forest shows 716 true negatives, 908 true positives, 19 false positives, "
    "and 16 false negatives. This means that out of 1,659 test instances, only 35 were misclassified — 19 "
    "legitimate URLs were incorrectly flagged as phishing, and 16 phishing URLs were missed. For a security "
    "application, the low false negative count is particularly important, as missing a phishing URL poses a "
    "greater risk than a false alarm."
)

add_para(
    "SVM's confusion matrix recorded 710 true negatives, 902 true positives, 25 false positives, and 22 false "
    "negatives. While still strong, the higher false negative count (22 vs 16) makes it less suitable as the "
    "primary classifier for this application."
)

add_para(
    "Based on these results, Random Forest was selected as the production model. It was saved using joblib "
    "and integrated into the web application for real-time classification."
)

# --- 4.7 ---
add_para("4.7 WEB-BASED USER INTERFACE", style="Heading 2")
add_para(
    "The user interface was developed using Faststrap, a component library built on Bootstrap 5, together with "
    "FastHTML for server-side rendering. The interface follows a single-page design with a cybersecurity-themed "
    "dark visual style, featuring a glass-morphism navigation bar, gradient backgrounds, and card-based layouts."
)

add_para(
    "The home page presents a hero section with a clear call-to-action, a URL input form for classification, "
    "a model performance comparison dashboard, and a feature extraction pipeline overview. When a user enters "
    "a URL and submits the form, HTMX sends an asynchronous POST request to the server, which extracts features, "
    "runs the classifier, and returns the result without a full page reload. The result is displayed as a colour-coded "
    "card — green for legitimate URLs and red for phishing — along with the model's confidence score."
)

add_image("home_desktop.png", width_inches=5.5, caption="Figure 4.2: PhishGuard home page showing the URL input form, model performance comparison, and feature extraction pipeline section.")

add_image("model_comparison.png", width_inches=5.5, caption="Figure 4.3: Model Performance Comparison dashboard showing accuracy, precision, recall, and F1-score for both classifiers.")

add_image("feature_pipeline.png", width_inches=5.5, caption="Figure 4.4: Feature Extraction Pipeline section displaying the five categories of URL features used for classification.")

add_para(
    "The interface is fully responsive and adapts to different screen sizes, from desktop monitors to mobile devices. "
    "This ensures accessibility across the range of devices that end users might employ."
)

# --- 4.7.1 ---
add_para("4.7.1 Classification Demonstration", style="Heading 2")
add_para(
    "To demonstrate the system's classification capability, two test cases were performed using URLs that were "
    "not part of the training or test datasets."
)

add_para(
    "The first test used https://www.google.com, a well-known legitimate website. The system correctly classified "
    "it as LEGITIMATE with 97.2% confidence. The second test used http://192.168.1.1.login-verify.xyz/secure/account, "
    "a URL constructed to exhibit multiple phishing indicators including an IP address in the hostname, a suspicious "
    "TLD (.xyz), and credential-harvesting keywords. The system correctly classified it as PHISHING with 98.7% confidence."
)

add_image("scan_legitimate.png", width_inches=5.5, caption="Figure 4.5: Classification result for https://www.google.com — correctly identified as LEGITIMATE with 97.2% confidence.")

add_image("scan_phishing.png", width_inches=5.5, caption="Figure 4.6: Classification result for a constructed phishing URL — correctly identified as PHISHING with 98.7% confidence.")

# --- 4.8 ---
add_para("4.8 SYSTEM TESTING", style="Heading 2")
add_para(
    "Testing was conducted at two levels. Unit tests were written to validate the feature extraction module, "
    "covering edge cases such as empty URLs, malformed inputs, IP address detection, suspicious TLD recognition, "
    "and keyword-based features. A total of 18 unit tests were implemented and all passed successfully."
)

add_para(
    "End-to-end testing was performed by submitting URLs through the web interface and verifying that the "
    "complete pipeline — from input parsing through feature extraction to model prediction and result display — "
    "functioned correctly. The system handled all test cases without errors, including URLs with unusual characters, "
    "missing schemes, and extremely long strings."
)

# --- 4.9 ---
add_para("4.9 DISCUSSION OF RESULTS", style="Heading 2")
add_para(
    "The experimental results confirm the findings reported in the literature reviewed in Chapter Two. Random Forest "
    "achieved 97.89% accuracy on the UCI dataset, which is consistent with the 95-99% range reported by Sahingoz et al. "
    "(2019) and other recent studies. The slight variation in exact figures across studies can be attributed to "
    "differences in data splitting, hyperparameter configurations, and random seed values."
)

add_para(
    "The superiority of Random Forest over SVM in this experiment aligns with the broader observation that ensemble "
    "methods tend to outperform single-model classifiers on structured tabular data with mixed feature types. "
    "Random Forest's ability to capture non-linear feature interactions without explicit kernel specification gives "
    "it an advantage in this domain."
)

add_para(
    "The recall of 98.27% for Random Forest is particularly noteworthy for a security application. In phishing "
    "detection, a false negative (failing to detect a phishing URL) is generally more costly than a false positive "
    "(incorrectly flagging a legitimate URL). The system's high recall means that it misses very few actual phishing "
    "attempts, which is the primary concern for end-user protection."
)

add_para(
    "The web interface demonstration confirms that the system is not merely a theoretical model but a functional "
    "prototype capable of real-time classification. The sub-second response time and intuitive interface make it "
    "suitable for practical use, even in its current academic prototype form."
)

# --- 4.10 ---
add_para("4.10 SUMMARY", style="Heading 2")
add_para(
    "This chapter presented the implementation and results of the phishing detection system. The system was built "
    "using Python with scikit-learn for machine learning and Faststrap with FastHTML for the user interface. "
    "The Random Forest classifier achieved 97.89% accuracy and 0.9811 F1-score on the held-out test set, outperforming "
    "SVM across all evaluation metrics. The web-based interface provides real-time URL classification with clear, "
    "colour-coded results. These outcomes satisfy the objectives stated in Chapter One and demonstrate the practical "
    "viability of machine learning for phishing URL detection."
)


# ===========================================================================
# CHAPTER FIVE
# ===========================================================================
add_para("CHAPTER FIVE", style="Heading 1")
add_para("SUMMARY, CONCLUSION AND RECOMMENDATIONS", style="Heading 1")

# --- 5.1 ---
add_para("5.1 SUMMARY OF THE STUDY", style="Heading 2")
add_para(
    "This project set out to design and implement a machine learning-based phishing detection system capable of "
    "classifying URLs as legitimate or malicious. The motivation for the study was the persistent and growing threat "
    "of phishing attacks, which continue to cause financial losses and data breaches despite traditional detection "
    "methods such as blacklists and rule-based filters."
)

add_para(
    "The system was developed following the Waterfall methodology, progressing through requirements analysis, "
    "design, implementation, testing, and deployment phases. The UCI Phishing Websites Dataset, containing 11,055 "
    "instances with 30 features, was used for training and evaluation. Two classification algorithms — Random Forest "
    "and Support Vector Machine — were trained with hyperparameter tuning via five-fold cross-validation."
)

add_para(
    "The Random Forest model achieved the best performance with 97.89% accuracy, 97.95% precision, 98.27% recall, "
    "and an F1-score of 0.9811 on the held-out test set. A web-based interface was developed using Faststrap and "
    "FastHTML, providing real-time URL classification with an intuitive, responsive design. The system was tested "
    "through both unit tests and end-to-end evaluation, confirming its correctness and stability."
)

# --- 5.2 ---
add_para("5.2 CONCLUSION", style="Heading 2")
add_para(
    "The results of this study demonstrate that machine learning techniques, when applied to structural and lexical "
    "URL features, can effectively distinguish phishing websites from legitimate ones. The Random Forest classifier's "
    "performance of 97.89% accuracy confirms the findings of previous research while extending them through a "
    "functional web-based prototype."
)

add_para(
    "The system successfully meets all five objectives outlined in Chapter One. It identifies and analyses the "
    "characteristics of phishing URLs through a 30-feature extraction module. It develops and evaluates classification "
    "models using established machine learning algorithms. It implements a prototype system that integrates the trained "
    "model for real-time classification through a web interface. And it compares the performance of Random Forest and "
    "SVM, providing evidence-based justification for the selection of Random Forest as the primary classifier."
)

add_para(
    "The project also demonstrates that effective phishing detection does not necessarily require complex deep learning "
    "architectures or specialised hardware. A well-designed feature extraction pipeline combined with a classical "
    "ensemble classifier can achieve performance comparable to more computationally intensive approaches, making it "
    "accessible for deployment in resource-constrained environments."
)

add_para(
    "However, the system is not without limitations. The 30 features are hand-crafted and may not capture all "
    "evolving phishing techniques. The model is static and does not adapt to new attack patterns without retraining. "
    "The system analyses only the URL itself, without examining page content, visual appearance, or brand similarity. "
    "These limitations present opportunities for future work."
)

# --- 5.3 ---
add_para("5.3 RECOMMENDATIONS", style="Heading 2")
add_para(
    "Based on the findings and limitations of this study, the following recommendations are made for future work:"
)

recommendations = [
    "Integration of content-based features — Future versions of the system could analyse the HTML content of "
    "web pages, including form structures, brand logo detection, and visual similarity to known legitimate sites. "
    "This would complement the URL-based features and improve detection of sophisticated phishing pages that use "
    "deceptive but structurally normal URLs.",

    "Adoption of deep learning techniques — Character-level convolutional neural networks (CNNs) or recurrent "
    "neural networks (RNNs) could be explored to learn URL features automatically, reducing reliance on "
    "hand-crafted feature engineering. These models may capture subtle patterns that manual feature selection misses.",

    "Real-time threat intelligence integration — Connecting the system to live threat feeds such as Google Safe "
    "Browsing, PhishTank, or OpenPhish would enable it to flag known malicious URLs instantly, combining the "
    "strengths of blacklist-based and machine learning-based detection.",

    "Incremental model updating — Implementing online learning or periodic retraining with newly discovered "
    "phishing samples would allow the model to adapt to evolving attack techniques without requiring complete "
    "retraining from scratch.",

    "Browser extension development — Packaging the classifier as a browser extension would provide real-time "
    "protection to users during their normal browsing activities, checking URLs before they are visited rather "
    "than requiring manual submission.",

    "Multi-class classification — Extending the system to distinguish between different types of phishing "
    "(e.g., credential harvesting, malware distribution, brand impersonation) would provide more actionable "
    "information for security analysts and incident response teams.",

    "Explainability and transparency — Incorporating techniques such as SHAP (SHapley Additive exPlanations) "
    "or LIME (Local Interpretable Model-agnostic Explanations) would allow the system to explain why a particular "
    "URL was classified as phishing, building user trust and supporting forensic analysis.",
]

for i, rec in enumerate(recommendations, 1):
    add_para(f"{i}. {rec}")

# --- 5.4 ---
add_para("5.4 CONTRIBUTIONS TO KNOWLEDGE", style="Heading 2")
add_para(
    "This project contributes to the field of cybersecurity and machine learning in the following ways:"
)

contributions = [
    "It provides a complete, reproducible implementation of a phishing detection system using freely available "
    "tools and datasets, serving as a reference for future academic work in this area.",

    "It demonstrates that Random Forest with carefully engineered URL features achieves performance comparable "
    "to more complex approaches, supporting the argument that simpler models should not be overlooked in favour "
    "of computationally expensive alternatives.",

    "It bridges the gap between theoretical model evaluation and practical deployment by delivering a functional "
    "web-based prototype, addressing a common limitation identified in the literature review.",

    "It provides a comparative analysis of Random Forest and SVM on the UCI Phishing Websites Dataset with "
    "rigorous hyperparameter tuning, contributing empirical evidence to the ongoing discussion about algorithm "
    "selection for URL-based phishing detection.",
]

for i, c in enumerate(contributions, 1):
    add_para(f"{i}. {c}")

# --- 5.5 ---
add_para("5.5 SUMMARY", style="Heading 2")
add_para(
    "This chapter summarised the study, drew conclusions from the experimental results, and provided recommendations "
    "for future work. The phishing detection system developed in this project demonstrates that machine learning, "
    "applied to structural URL features, can achieve high accuracy in distinguishing phishing websites from legitimate "
    "ones. The Random Forest classifier's 97.89% accuracy and the functional web interface confirm the practical "
    "viability of the approach. While limitations exist, the system provides a solid foundation that can be extended "
    "with content analysis, deep learning, and real-time threat intelligence to build increasingly robust phishing "
    "detection solutions."
)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
output_path = PROJECT_ROOT / "Chapter 4 and 5.docx"
doc.save(str(output_path))
print(f"Document saved to: {output_path}")
