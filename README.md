# Emotion Classification (LinearSVC)

This repository contains a simple emotion classification script using TF-IDF and a LinearSVC model. The main script is `MAIN.PY` and expects a semicolon-separated dataset file `train.txt` with two columns: text and emotion.

**Requirements:**
- Python 3.8+
- numpy, pandas, scikit-learn, matplotlib, seaborn, nltk

Install dependencies:

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# or Windows CMD
.\venv\Scripts\activate

pip install numpy pandas scikit-learn matplotlib seaborn nltk
```

**Dataset:**
- `train.txt` should be semicolon-separated with no header, e.g.:

```
I am so happy today;joy
I am furious about this;anger
```

The script performs basic preprocessing (lowercasing, removing special characters and extra spaces), encodes emotion labels, splits the data, vectorizes with TF-IDF, trains a `LinearSVC` model, and prints accuracy, a classification report, and a confusion matrix.

**Run:**

```bash
python MAIN.PY
```

**What you'll see:**
- Dataset shape and class counts
- Train/Test split sizes
- TF-IDF matrix shapes
- Accuracy, classification report, and confusion matrix

**Notes & suggestions:**
- Consider adding a `requirements.txt` file for reproducibility.
- If you plan to use NLTK tokenizers or stopwords, download required NLTK data (e.g., `nltk.download('punkt')`).
- For production or larger datasets, try cross-validation, hyperparameter tuning, or switching to `LogisticRegression`/`RandomForest`/`transformer` models.

**License:**
Choose a license for your repository (e.g., MIT).
