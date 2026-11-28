import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import safety_model_v1 as model


class TestSafetyModel(unittest.TestCase):
    def test_clip(self):
        self.assertEqual(model.clip01(-1), 0.0)
        self.assertEqual(model.clip01(2), 1.0)

    def test_js_identity(self):
        value = model.js_similarity(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4]))
        self.assertAlmostEqual(value, 1.0, places=12)

    def test_source_registry_covers_processed_sources(self):
        import csv
        def source_ids(path):
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                return {row["source_id"] for row in csv.DictReader(handle)}
        registry = source_ids(ROOT / "provenance" / "source_registry.csv")
        for name in ["hemolysis_raw.csv", "mtt_raw.csv", "elisa_raw.csv", "flow_quadrants.csv", "external_qualitative_evidence.csv"]:
            ids = source_ids(ROOT / "data" / "processed" / name)
            self.assertTrue(ids <= registry, (name, ids - registry))

    def test_direct_csv_values_match_processed_tables(self):
        import csv
        def read_rows(path):
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                return list(csv.reader(handle))
        def read_dicts(path):
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))

        mtt_source = read_rows(ROOT / "data" / "raw" / "csv" / "mtt_direct_export.csv")[2:]
        mtt_processed = read_dicts(ROOT / "data" / "processed" / "mtt_raw.csv")
        for source_row in mtt_source:
            concentration = float(source_row[0])
            block = [r for r in mtt_processed if float(r["concentration_ug_ml"]) == concentration]
            self.assertEqual([float(r["absorbance"]) for r in block], [float(x) for x in source_row[1:4]])
            self.assertEqual([float(r["viability_percent_source"]) for r in block], [float(x) for x in source_row[4:7]])

        hem_source = read_rows(ROOT / "data" / "raw" / "csv" / "hemolysis_direct_export.csv")[2:]
        hem_processed = read_dicts(ROOT / "data" / "processed" / "hemolysis_raw.csv")
        group_map = {"NaCl":"NaCl_negative", "Water":"Water_positive", "50 μg/mL":"50 ug/mL", "100 μg/mL":"100 ug/mL", "200 μg/mL":"200 ug/mL", "400 μg/mL":"400 ug/mL"}
        for source_row in hem_source:
            block = [r for r in hem_processed if r["group"] == group_map[source_row[0]]]
            self.assertEqual([float(r["absorbance"]) for r in block], [float(x) for x in source_row[1:4]])
            self.assertEqual([float(r["hemolysis_percent_source"]) for r in block], [float(x) for x in source_row[7:10]])


if __name__ == "__main__":
    unittest.main()
