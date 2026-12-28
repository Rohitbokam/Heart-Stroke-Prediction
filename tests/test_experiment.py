import unittest
import json
from pathlib import Path
from fastapi.testclient import TestClient
from experiment import synthetic_data, run_experiment
from main import app


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_experiment()
        cls.client = TestClient(app)

    def test_data_is_deterministic_and_artificial(self):
        x, y = synthetic_data()
        other_x, other_y = synthetic_data()
        self.assertTrue(x.equals(other_x))
        self.assertTrue((y == other_y).all())
        self.assertEqual(x.shape, (600, 3))
        self.assertEqual(set(y), {0, 1})

    def test_six_models_and_holdout(self):
        self.assertEqual(len(self.result["results"]), 6)
        self.assertEqual(self.result["training_rows"] + self.result["test_rows"], 600)
        for row in self.result["results"]:
            self.assertTrue(0 <= row["balanced_accuracy"] <= 1)
            self.assertEqual(sum(sum(line) for line in row["confusion_matrix"]), 150)

    def test_reproducibility(self):
        self.assertEqual(self.result, run_experiment())

    def test_published_demo_matches_reproduced_metrics(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "experiment.json"
        self.assertEqual(json.loads(path.read_text()), self.result)

    def test_health_and_metrics(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/metrics").json()["results"], self.result["results"])

    def test_prediction_for_all_preset_examples(self):
        for example, item in self.result["examples"].items():
            response = self.client.post("/predict", json={"example": example})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["label"], item["label"])
            self.assertIn("Artificial labels", response.json()["notice"])

    def test_unknown_and_extra_fields_rejected(self):
        for payload in ({"example": "D"}, {}, {"example": "A", "age": 42}):
            self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)


if __name__ == "__main__":
    unittest.main()
