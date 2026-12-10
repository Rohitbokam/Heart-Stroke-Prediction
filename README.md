# Heart Stroke Prediction

An educational machine-learning project that explores stroke-risk classification with a Jupyter notebook and a Python FastAPI backend. It is not a medical device and must not be used for diagnosis, treatment, or decisions about patient care.

## Project files

- [`heartstroke.ipynb`](heartstroke.ipynb): Jupyter notebook for the machine-learning work.
- [`dataset.csv`](dataset.csv): Tabular data included with the project.
- [`main.py`](main.py): FastAPI backend for generating a prediction from input features.
- The `.pkl` files at the repository root are saved classifiers, including logistic regression, decision tree, random forest, SVM, KNN, and AdaBoost. Only load pickle files from sources you trust.

## Explore the project

Start with the notebook to review the analysis and model work, then read `main.py` to see how the backend uses a saved model. Use synthetic inputs only. The API includes a call to an external AI service, so do not submit real patient data or other personal health information.

## Configure the Gemini API key (optional)

[`main.py`](main.py) reads `GEMINI_API_KEY` from the environment when the FastAPI backend starts. Set it in the same terminal that launches the backend, or in your hosting provider’s secrets settings. Do not paste a real key into `main.py`, this README, or any tracked file.

**PowerShell**

```powershell
$env:GEMINI_API_KEY = "your-new-key"
```

**Bash or zsh**

```sh
export GEMINI_API_KEY="your-new-key"
```

Restart the backend after changing the variable. Without it, the classifier still returns a prediction and probability, but Gemini recommendations are unavailable. Use a newly issued key if your previous key was exposed.
