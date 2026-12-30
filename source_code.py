import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.corpus import wordnet

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

import seaborn as sns
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, scrolledtext


# ─────────────────────────────────────────
# Download required NLTK data
# ─────────────────────────────────────────
def download_nltk_resources():
    for resource in ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4']:
        nltk.download(resource, quiet=True)



# ══════════════════════════════════════════
# PART 1 — Data Cleaning & Preprocessing
# ══════════════════════════════════════════
def clean_review_text(text):
    """Remove URLs, HTML tags, special characters, and normalize whitespace."""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def run_part1():
    """Load and clean the dataset."""
    print("\n" + "="*50)
    print("PART 1 — Data Cleaning & Preprocessing")
    print("="*50)

    try:
        df = pd.read_csv('deceptive-opinion.csv')
        print("✔ Dataset loaded successfully!")
    except FileNotFoundError:
        print("✘ Error: 'deceptive-opinion.csv' not found in the current folder.")
        raise

    print("Starting data cleaning process...")
    df['cleaned_text'] = df['text'].apply(clean_review_text)
    df.to_csv('cleaned_deceptive_opinion.csv', index=False)
    print("✔ Cleaning complete! Saved as 'cleaned_deceptive_opinion.csv'")
    return df


# ══════════════════════════════════════════
# PART 2 — Text Normalization (Porter Stemmer)
# ══════════════════════════════════════════
stemmer = PorterStemmer()

def stem_text(text):
    """Tokenize and stem the given text."""
    tokens = word_tokenize(str(text))
    return " ".join(stemmer.stem(token) for token in tokens)


def run_part2():
    """Apply stemming to the cleaned dataset."""
    print("\n" + "="*50)
    print("PART 2 — Text Normalization (Porter Stemmer)")
    print("="*50)

    try:
        df = pd.read_csv('cleaned_deceptive_opinion.csv')
        print("✔ Cleaned dataset loaded successfully!")
    except FileNotFoundError:
        print("✘ Error: Run Part 1 first.")
        raise

    print("Starting stemming process...")
    df['stemmed_text'] = df['cleaned_text'].apply(stem_text)
    df.to_csv('stemmed_deceptive_opinion.csv', index=False)
    print("✔ Stemming complete! Saved as 'stemmed_deceptive_opinion.csv'")
    return df


# ══════════════════════════════════════════
# PART 3 — Logistic Regression Classifier
# ══════════════════════════════════════════
def run_logistic_regression(data):
    """Train and evaluate a Logistic Regression model."""
    print("\n" + "="*50)
    print("PART 3 — Logistic Regression Classifier")
    print("="*50)

    X = data['stemmed_text'].astype(str)
    y = data['deceptive']

    vectorizer = CountVectorizer(stop_words='english')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    lr_classifier = LogisticRegression(solver='liblinear', max_iter=1000)
    lr_classifier.fit(X_train, y_train)

    y_pred = lr_classifier.predict(X_test)

    print("--- Logistic Regression Model Performance ---")
    print(f"Total Samples Tested : {len(y_test)}")
    print(f"Accuracy Score       : {accuracy_score(y_test, y_pred):.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))

    return lr_classifier, vectorizer


# ══════════════════════════════════════════
# PART 4 — Decision Tree Classifier
# ══════════════════════════════════════════
def run_decision_tree(data):
    """Train and evaluate a Decision Tree model."""
    print("\n" + "="*50)
    print("PART 4 — Decision Tree Classifier")
    print("="*50)

    X_tree = data['stemmed_text'].astype(str)
    y_tree = data['deceptive']

    cv_tree = CountVectorizer(stop_words='english')
    X_train_dt, X_test_dt, y_train_dt, y_test_dt = train_test_split(
        X_tree, y_tree, test_size=0.2, random_state=42, stratify=y_tree
    )
    X_train_dt = cv_tree.fit_transform(X_train_dt)
    X_test_dt = cv_tree.transform(X_test_dt)

    dt_classifier = DecisionTreeClassifier(criterion='entropy', random_state=42)
    dt_classifier.fit(X_train_dt, y_train_dt)

    dt_predictions = dt_classifier.predict(X_test_dt)

    print("--- Decision Tree Model Performance ---")
    print(f"Model Accuracy: {accuracy_score(y_test_dt, dt_predictions):.4f}")
    print("\nClassification Metrics:")
    print(classification_report(y_test_dt, dt_predictions))

    return dt_classifier, cv_tree


# ══════════════════════════════════════════
# PART 5 — Sentiment & Exaggeration Scoring
# ══════════════════════════════════════════
positive_lexicon = {stemmer.stem(w) for w in {
    'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
    'outstanding', 'perfect', 'love', 'best', 'beautiful', 'fabulous',
    'superb', 'awesome', 'brilliant', 'happy', 'satisfied', 'recommend',
    'clean', 'comfortable', 'friendly', 'pleasant', 'enjoy', 'nice'
}}

negative_lexicon = {stemmer.stem(w) for w in {
    'bad', 'terrible', 'awful', 'horrible', 'worst', 'poor',
    'disappointed', 'disgusting', 'unacceptable', 'dirty',
    'rude', 'unprofessional', 'hate', 'sad', 'angry',
    'noisy', 'uncomfortable', 'broken', 'slow', 'expensive'
}}

exaggeration_lexicon = {stemmer.stem(w) for w in {
    'extremely', 'absolutely', 'completely', 'incredibly',
    'highly', 'deeply', 'literally', 'unbelievably', 'truly',
    'very', 'too', 'exceptionally', 'ridiculously', 'insanely'
}}


def calculate_lexicon_scores(text):
    """Return (pos_count, neg_count, sentiment_score, exagg_count, normalized_score)."""
    if not isinstance(text, str) or not text.strip():
        return pd.Series([0, 0, 0, 0, 0])

    words = text.split()
    total_words = max(len(words), 1)
    pos_count = neg_count = exagg_count = 0

    for word in words:
        if word in positive_lexicon:
            pos_count += 1
        elif word in negative_lexicon:
            neg_count += 1
        if word in exaggeration_lexicon:
            exagg_count += 1

    sentiment_score = pos_count - neg_count
    normalized_score = round(sentiment_score / total_words, 4)
    return pd.Series([pos_count, neg_count, sentiment_score, exagg_count, normalized_score])


def run_sentiment_scoring(data):
    """Apply lexicon-based sentiment and exaggeration scoring."""
    print("\n" + "="*50)
    print("PART 5 — Sentiment & Exaggeration Scoring")
    print("="*50)

    print("Starting sentiment analysis and exaggeration scoring...")
    data[['positive_count', 'negative_count', 'sentiment_score',
          'exaggeration_score', 'normalized_score']] = data['stemmed_text'].apply(calculate_lexicon_scores)

    data.to_csv('lexicon_scored_reviews.csv', index=False)
    print("✔ Scoring complete! Saved as 'lexicon_scored_reviews.csv'")
    print("\nSample of Lexicon Scoring Results:")
    print(data[['stemmed_text', 'sentiment_score', 'exaggeration_score', 'normalized_score']].head())
    return data


# ══════════════════════════════════════════
# PART 6 — Wu-Palmer Semantic Similarity
# ══════════════════════════════════════════
seed_words = [
    "excellent", "amazing", "perfect", "fantastic",
    "wonderful", "best", "outstanding", "superb",
    "terrible", "awful", "horrible", "worst",
    "flawless", "incredible", "unbelievable"
]
stemmed_seed_words = [stemmer.stem(w) for w in seed_words]


def get_wup_score(word):
    """Compute max Wu-Palmer similarity of a word against all seed words."""
    word_synsets = wordnet.synsets(word)
    if not word_synsets:
        return 0

    max_score = 0
    for suspicious_word in stemmed_seed_words:
        suspicious_synsets = wordnet.synsets(suspicious_word)
        if suspicious_synsets:
            score = word_synsets[0].wup_similarity(suspicious_synsets[0])
            if score is not None and score > max_score:
                max_score = score
    return round(max_score, 4)


def calculate_semantic_score(text):
    """Return average WUP score across all words in the text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    words = text.split()
    scores = [get_wup_score(w) for w in words]
    return round(sum(scores) / len(scores), 4) if scores else 0


def run_wup_scoring(df):
    """Apply Wu-Palmer semantic scoring and generate plots."""
    print("\n" + "="*50)
    print("PART 6 — Wu-Palmer Semantic Similarity")
    print("="*50)

    print("Starting Wu-Palmer scoring... (this may take a few minutes)")
    df["wup_semantic_score"] = df["stemmed_text"].apply(calculate_semantic_score)
    df.to_csv("final_reviews_with_wup.csv", index=False)
    print("✔ Wu-Palmer scoring complete! Saved as 'final_reviews_with_wup.csv'")

    # ── Plots ──
    # Bar chart
    grouped = df.groupby("deceptive")["wup_semantic_score"].mean()
    grouped.plot(kind="bar", figsize=(8, 5))
    plt.ylim(0.255, 0.27)
    plt.title("Average WUP Score: Fake vs Real Reviews")
    plt.xlabel("Review Type")
    plt.ylabel("Average WUP Score")
    plt.tight_layout()
    plt.show()

    # Sentiment vs WUP scatter
    plt.figure(figsize=(8, 5))
    plt.scatter(df["sentiment_score"], df["wup_semantic_score"])
    plt.title("Sentiment Score vs WUP Score")
    plt.xlabel("Sentiment Score")
    plt.ylabel("WUP Semantic Score")
    plt.tight_layout()
    plt.show()

    # Exaggeration vs WUP scatter
    plt.figure(figsize=(8, 5))
    plt.scatter(df["exaggeration_score"], df["wup_semantic_score"])
    plt.title("Exaggeration Score vs WUP Score")
    plt.xlabel("Exaggeration Score")
    plt.ylabel("WUP Semantic Score")
    plt.tight_layout()
    plt.show()

    # Top 20 suspicious reviews
    print("\nTop 20 Most Suspicious Reviews:")
    top_reviews = df.sort_values(by="wup_semantic_score", ascending=False)
    print(top_reviews[["stemmed_text", "wup_semantic_score"]].head(20))
    return df


# ══════════════════════════════════════════
# PART 7 — Naive Bayes Classifier
# ══════════════════════════════════════════
def run_naive_bayes(data):
    """Train and evaluate a Naive Bayes model with confusion matrix plot."""
    print("\n" + "="*50)
    print("PART 7 — Naive Bayes Classifier")
    print("="*50)

    X = data['stemmed_text'].astype(str)
    y = data['deceptive']

    cv = CountVectorizer(stop_words='english')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = cv.fit_transform(X_train)
    X_test = cv.transform(X_test)

    nb_classifier = MultinomialNB()
    nb_classifier.fit(X_train, y_train)
    predictions = nb_classifier.predict(X_test)

    print("="*40)
    print("   NAIVE BAYES MODEL PERFORMANCE")
    print("="*40)
    print(f"Model Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, predictions)
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Truthful", "Deceptive"]
    )
    disp.plot()
    plt.title("Confusion Matrix - Naive Bayes")
    plt.tight_layout()
    plt.show()

    return nb_classifier, cv


# ══════════════════════════════════════════
# GUI — Tkinter (replaces ipywidgets)
# ══════════════════════════════════════════
def launch_gui(nb_classifier, lr_classifier, dt_classifier, cv, lr_cv, dt_cv,
               calculate_lexicon_scores, calculate_semantic_score, stem_text):
    """Launch a Tkinter-based GUI for single review analysis."""

    def on_process():
        raw_text = input_text.get("1.0", tk.END).strip()
        if not raw_text:
            return

        cleaned = clean_review_text(raw_text)
        stemmed = stem_text(cleaned)
        review_vector = cv.transform([stemmed])

        try:
            nb_result = nb_classifier.predict(review_vector)[0].upper()
            box1_var.set(f"Result: {nb_result}")

            lr_result = lr_classifier.predict(lr_cv.transform([stemmed]))[0].upper()
            box2_var.set(f"Result: {lr_result}")

            dt_result = dt_classifier.predict(dt_cv.transform([stemmed]))[0].upper()
            box3_var.set(f"Result: {dt_result}")

            scores = calculate_lexicon_scores(stemmed)
            pos_c, neg_c, sent_s, exagg_c, norm_s = scores
            if exagg_c >= 1 or abs(sent_s) >= 3:
                box4_var.set(f"Result: DECEPTIVE (Exagg={int(exagg_c)}, Sent={int(sent_s)})")
            else:
                box4_var.set("Result: TRUTHFUL")

            wup_score = calculate_semantic_score(stemmed)
            if wup_score > 0.255:
                box5_var.set(f"Result: DECEPTIVE (WUP: {wup_score})")
            else:
                box5_var.set(f"Result: TRUTHFUL (WUP: {wup_score})")

        except Exception as e:
            box1_var.set(f"Error: {e}")

    # ── Window setup ──
    root = tk.Tk()
    root.title("Deceptive Review Detector")
    root.geometry("750x520")
    root.resizable(False, False)

    padding = {"padx": 15, "pady": 6}

    tk.Label(root, text="Input Review:", font=("Helvetica", 11, "bold")).pack(anchor="w", **padding)
    input_text = scrolledtext.ScrolledText(root, width=85, height=6, wrap=tk.WORD)
    input_text.pack(padx=15)

    tk.Button(root, text="Process", bg="#1a73e8", fg="white",
              font=("Helvetica", 11, "bold"), width=20, height=2,
              command=on_process).pack(pady=10)

    results_frame = tk.Frame(root)
    results_frame.pack(fill="x", padx=15)

    labels = [
        "Algorithm 1 — Naive Bayes:",
        "Algorithm 2 — Logistic Regression:",
        "Algorithm 3 — Decision Tree:",
        "Algorithm 4 — Sentiment Analysis:",
        "Algorithm 5 — Wu-Palmer Semantic:",
    ]
    box_vars = []
    for label in labels:
        row = tk.Frame(results_frame)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, width=35, anchor="w",
                 font=("Helvetica", 10)).pack(side="left")
        var = tk.StringVar(value="—")
        tk.Entry(row, textvariable=var, width=50,
                 state="readonly", font=("Courier", 10)).pack(side="left")
        box_vars.append(var)

    box1_var, box2_var, box3_var, box4_var, box5_var = box_vars

    root.mainloop()


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════
if __name__ == "__main__":
    download_nltk_resources()
    df_clean = run_part1()
    df_stemmed = run_part2()

    # Load stemmed data for model training
    stemmed_data = pd.read_csv('stemmed_deceptive_opinion.csv')

    lr_model, lr_cv     = run_logistic_regression(stemmed_data)
    dt_model, dt_cv     = run_decision_tree(stemmed_data)
    df_lexicon          = run_sentiment_scoring(stemmed_data.copy())
    df_wup              = run_wup_scoring(df_lexicon.copy())
    nb_model, nb_cv     = run_naive_bayes(stemmed_data)

    print("\n" + "="*50)
    print("All parts complete! Launching GUI...")
    print("="*50)

    # Launch GUI with each model’s training vocabulary
    launch_gui(
        nb_classifier=nb_model,
        lr_classifier=lr_model,
        dt_classifier=dt_model,
        cv=nb_cv, lr_cv=lr_cv, dt_cv=dt_cv,
        calculate_lexicon_scores=calculate_lexicon_scores,
        calculate_semantic_score=calculate_semantic_score,
        stem_text=stem_text
    )
