# Fake Review Detection

Classifies review text using three supervised classifiers, sentiment indicators and word similarity.

## Getting started

Use an isolated Python environment from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Keep deceptive-opinion.csv in the project root. Run `python source_code.py` with Tk available. Initial setup downloads NLTK resources. Close the plots to reach the interactive window.

## Project files

- Start with `source_code.py`.

## Notes

Vectorizers are fitted on training texts only. Each classifier receives its own vocabulary.

## Data

Provide the input dataset separately. No source records, fitted models or saved notebook outputs are included.
