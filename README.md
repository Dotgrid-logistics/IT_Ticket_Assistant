# AI-Powered IT Support Ticket Assistant

An end-to-end Python notebook that triages plain-language IT support tickets without relying on external LLM APIs. Given an employee's problem description, the system predicts a **category** and **priority**, **routes** the ticket to the right team (or human triage), provides **first troubleshooting steps**, surfaces **explanations** (similar past tickets and priority-driving keywords), flags potential **Security** incidents, and includes an interactive widget for testing and logging feedback.

## What It Does

* **Category Prediction:** Classifies tickets into one of 8 categories (*Network*, *Hardware*, *Software*, *Account Access*, *Email*, *Printer*, *Security*, *Cloud & Storage*) using `all-MiniLM-L6-v2` sentence embeddings paired with Logistic Regression.
* **Priority Prediction:** Classifies tickets into *Low*, *Medium*, *High*, or *Critical* using a TF-IDF pipeline (1–2 n-grams, `min_df=2`, `sublinear_tf=True`) paired with Logistic Regression.
* **Routing & Troubleshooting:** Maps categories to support teams and first-line troubleshooting checklists via explicit lookup tables, with a human-escalation path when confidence is low (`< 0.50`) or the description is too vague.
* **Security Escalation & Guardrails:** Copies `Security Team (SOC)` whenever `P(Security) >= 0.15`, enforces a `High` priority floor on `Security` issues, and raises wide-impact phrasing (such as `"whole office"` or `"nobody"`) to `Critical`.
* **Explanations:** Displays top non-function priority keywords from the TF-IDF Logistic Regression weights and up to 3 diverse similar single-issue tickets via cosine similarity on embeddings.
* **Interactive Widget:** Provides an `ipywidgets` UI to triage custom complaints and log category corrections to `feedback_log.csv`.

## How to Run

1. Open the notebook in **Google Colab** (or a Jupyter environment with `ipywidgets` enabled).
2. Select **Runtime → Run all** and wait roughly **5 minutes** for `sentence-transformers` installation, model download, embedding encoding, cross-validation, and evaluation to finish.
3. Scroll to **Section 10 (Try it yourself)** to enter custom ticket descriptions and test the live widget.

### Dependencies & Generated Artifacts

* **Packages:** `sentence-transformers`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `ipywidgets`, and standard library modules (`re`, `random`, `os`, `datetime`).
* **Pretrained Encoder:** `all-MiniLM-L6-v2` (384-dimensional embeddings) running locally in the notebook environment with no external LLM API calls.
* **Files Written:**
  * `it_tickets_synthetic.csv` — generated dataset (`7,982` deduplicated rows from `8,000` sampled tickets).
  * `feedback_log.csv` — appended when users save category corrections in the interactive widget.

## Dataset & Split Design

Rather than using a public dataset that lacked priority labels, had stripped punctuation/words, and contained overlapping tags, the notebook implements a seeded (`SEED = 42`) synthetic ticket generator:

* **Template-Level Train / Val / Test Split:** Each category defines roughly 18–21 problem templates with slot values (`device`, `app`, `place`, `folder`). Templates are assigned to `train`, `val`, or `test` **before** generating tickets (`3` test, `3` val, and the remainder train per category), preventing the model from merely memorizing seen problem phrasings.
* **Ambiguity & Label Noise:** Priority is sampled from category-specific weights and urgency phrases, but **15%** of tickets omit urgency phrases and **3%** have priority labels shifted by one level to simulate human disagreement.
* **Multi-Issue & Surface Noise:** **7%** of tickets append a second problem from another category (labelled by the first issue mentioned), alongside greetings, sign-offs, context lines, slang replacements, casing variations, and character-level typos.
* **Text Preprocessing:** Sentence embeddings are computed on raw complaint text, while TF-IDF models use `clean_text` (lowercasing, stripping non-alphanumeric characters except spaces/apostrophes, and collapsing whitespace).

## Model Selection & Evaluation Results

### 5-Fold Template-Grouped Cross-Validation (`dev` set: `6,802` train + val tickets)

Folds group problem templates evenly per category and score **Macro F1** (`mean_macro_f1` ± `std`), showing why a hybrid representation was chosen:

| Target | Model | Mean Macro F1 | Std |
| :--- | :--- | :---: | :---: |
| `category` | Embeddings + Logistic Regression | **0.797** | 0.039 |
| `category` | TF-IDF + Logistic Regression | 0.397 | 0.111 |
| `category` | TF-IDF + Linear SVM | 0.317 | 0.072 |
| `category` | TF-IDF + Naive Bayes | 0.264 | 0.090 |
| `priority` | TF-IDF + Logistic Regression | **0.881** | 0.008 |
| `priority` | TF-IDF + Linear SVM | 0.875 | 0.004 |
| `priority` | TF-IDF + Naive Bayes | 0.839 | 0.016 |
| `priority` | Embeddings + Logistic Regression | 0.607 | 0.029 |

### Threshold Tuning (Out-of-Fold on `dev`)

* **Auto-Handle Confidence Cut-Off (`CATEGORY_THRESHOLD = 0.5`):** At `0.5`, **83.8%** of tickets are auto-handled with **0.880** accuracy (vs. **100.0%** handled at **0.825** accuracy with `0.0` threshold, or **47.9%** handled at **0.947** accuracy with `0.8`).
* **Security Copy Cut-Off (`SECURITY_FLAG = 0.15`):** Normal top-1 prediction catches **43.9%** of Security tickets; flagging when `P(Security) >= 0.15` catches **76.9%** of Security tickets while flagging **5.7%** of non-Security tickets.

### Unseen Test Set (`1,180` tickets, plain models without safety rules)

* **Category (Embeddings + Logistic Regression):** **0.91** overall accuracy, **0.92** macro precision, **0.88** macro recall, and **0.89** macro F1 (with *Security* recall at `0.47` prior to the `0.15` copy threshold).
* **Priority (TF-IDF + Logistic Regression):** **0.87** overall accuracy, **0.89** macro precision, **0.85** macro recall, and **0.86** macro F1.

### Custom Hand-Written Test Set (`42` clear tickets, including `4` two-problem tickets)

* **Category on Auto-Handled Tickets:** **37 of 41 (90%)** correct (`1` ticket sent to a human; `4` misrouted).
* **Priority on `38` Rated Tickets:** **21 of 38 (55%)** exact match and **92%** within one priority level (vs. **34%** always-`Medium` baseline), with **1 of 4** `Critical` tickets ranked `Low`/`Medium`.

## Known Limitations

* **Synthetic Training Data:** Real tickets are messier than generated text, so real-world accuracy will likely be lower and confidence/Security thresholds should be recalibrated on real labelled tickets.
* **Text-Only Priority:** Priority is weaker than category and falls back to topic base rates when urgency cues are absent; production deployments should incorporate external context such as affected user count, system outage status, and reporter role.
* **Category Overlap & First-Issue Rule:** Boundaries such as shared drives (*Network* vs. *Cloud & Storage*) and phishing (*Email* vs. *Security*) can blur, and labelling multi-issue tickets by the first problem mentioned is a simplification.
* **Session-Scoped Feedback:** Appended `feedback_log.csv` rows persist only for the active Colab session unless exported or connected to durable storage.
```
