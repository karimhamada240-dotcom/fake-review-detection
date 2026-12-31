# Fake Review Detection

Compare three text classifiers and two language-based scores for detecting deceptive reviews in a Tkinter desktop demo.

## What the demo compares

| Approach | Output |
| --- | --- |
| Naive Bayes, logistic regression and a decision tree | A predicted class for each model |
| Lexicon scoring | Counts and scores for sentiment and exaggeration |
| Wu–Palmer similarity | A semantic similarity score derived from WordNet |

Each classifier fits a word-count vocabulary on its own training split. The interface reuses that vocabulary when it transforms a new review. A score or a prediction alone cannot establish that a person wrote a deceptive review.

## Prepare the data

Provide a local `deceptive-opinion.csv` containing English review text in `text` and the corresponding label in `deceptive`. Include both classes in sufficient numbers for training and evaluation. Use a dataset you are allowed to process. The repository contains no review corpus.

## Run on Windows

Use Python with Tk installed. From PowerShell at the repository root, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```powershell
python source_code.py
```

The first run downloads NLTK tokenizer and WordNet resources. Close the plots as they appear to reach the interface. Try a short invented review, then compare how the classifiers respond when you change a few words.

[The source file](source_code.py) includes preprocessing, training, score calculation and the GUI. Generated CSVs can contain the original review text. Keep them local.
