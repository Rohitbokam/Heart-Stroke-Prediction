# Heart Stroke Prediction

An educational machine-learning project that explores stroke-risk classification with a Jupyter notebook and a Python FastAPI backend. It is not a medical device and must not be used for diagnosis, treatment, or decisions about patient care.

## Project files

- [`heartstroke.ipynb`](heartstroke.ipynb): Jupyter notebook for the machine-learning work.
- [`dataset.csv`](dataset.csv): Tabular data included with the project.
- [`main.py`](main.py): FastAPI backend for generating a prediction from input features.
- The `.pkl` files at the repository root are saved classifiers, including logistic regression, decision tree, random forest, SVM, KNN, and AdaBoost. Only load pickle files from sources you trust.

## Explore the project

Start with the notebook to review the analysis and model work, then read `main.py` to see how the backend uses a saved model. Use synthetic inputs only. The API includes a call to an external AI service, so do not submit real patient data or other personal health information.
