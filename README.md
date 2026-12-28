# Heart Stroke Prediction — educational classifier lab

This project began as a comparison of six baseline classifiers on a tabular dataset. Its supported demonstration now deliberately uses only **artificial data**, with a fictional target. It does not estimate disease risk, diagnose, provide medication advice, or send data to an AI service.

## Reproduce the demonstration

Use Python 3.12 in a fresh virtual environment. From the repository root:

    python -m pip install -r requirements.txt
    python experiment.py
    python -m unittest discover -s tests -v
    python -m uvicorn main:app --host 127.0.0.1 --port 8000

Open http://localhost:8000/docs to try the API with named examples A, B, and C; no patient attributes are accepted. For the static browser demo, run **python -m http.server 8080 --directory docs** and visit http://localhost:8080. Its table displays precomputed evidence; it does not train in the browser.

To regenerate the evidence: **python experiment.py > docs/experiment.json**. The tests check the published JSON against a fresh experiment.

## Case study and design decisions

The original implementation used inconsistent hand-coded category mappings and a hard-coded cutoff, with external AI recommendations. The current API avoids these issues by isolating the educational ML workflow, removing external recommendations, and limiting input to named synthetic fixtures. It trains six models using one stratified split and fits preprocessing on training data only. Balanced accuracy and confusion matrices illustrate why a single accuracy number is incomplete.

- [experiment.py](experiment.py) — 600 deterministic generated rows, 450 train and 150 test.
- [docs/experiment.json](docs/experiment.json) — actual generated comparison and preset outputs.
- [main.py](main.py) — local FastAPI endpoints for metrics and preset class labels.
- [tests/test_experiment.py](tests/test_experiment.py) — reproducibility, evaluation accounting, API contracts, invalid requests and evidence consistency.
- Historical notebook, CSV, pickle artifacts, and React project remain archived in place; they are not required or loaded in the supported demonstration. The legacy frontend is incompatible with the new API and should not be used for medical predictions. Historical results and dataset rights/provenance have not been revalidated.

## Limitations

The synthetic label is generated from a simple mathematical rule. Metrics apply only to the artificial held-out split and cannot establish generalization, fairness, calibration, or clinical validity. No production hosting, medical users or clinical testing is claimed. Code improvements and tests were AI assisted.

## Verification (December 2026)

All 7 automated tests passed under Python 3.12 (including the FastAPI test client and exact evidence regeneration). A headless browser was unavailable in the checking environment, so the static page has not been browser-verified. The API is tested locally, not deployed publicly.
