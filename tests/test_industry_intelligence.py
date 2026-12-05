import unittest

import pandas as pd

from datanex.industry_intelligence import analyze_industry


def metric(result, label):
    return next(item["value"] for item in result["kpis"] if item["label"] == label)


class IndustryIntelligenceTests(unittest.TestCase):
    def test_retail_profit_requires_cost_data_and_uses_units(self):
        frame = pd.DataFrame({
            "product_name": ["A", "B"],
            "quantity_sold": [3, 2],
            "selling_price": [10, 20],
            "unit_cost": [4, 5],
        })
        result = analyze_industry(frame, "Retail")
        self.assertEqual(metric(result, "Recorded revenue"), "70.00")
        self.assertEqual(metric(result, "Gross profit"), "48.00")
        without_cost = analyze_industry(frame.drop(columns="unit_cost"), "Retail")
        self.assertNotIn("Gross profit", [item["label"] for item in without_cost["kpis"]])

    def test_healthcare_reports_operations_without_clinical_advice(self):
        frame = pd.DataFrame({
            "arrival_date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-02"]),
            "wait_minutes": [10, 30, 50],
            "occupied_beds": [8, 9, 4],
            "bed_capacity": [10, 10, 10],
        })
        result = analyze_industry(frame, "Healthcare")
        self.assertEqual(metric(result, "Median recorded wait"), "30.0 dataset units")
        self.assertEqual(metric(result, "Mean row-level bed occupancy"), "70.0%")
        self.assertNotIn("diagnos", str(result).lower())
        self.assertNotIn("treatment recommendation", str(result).lower())

    def test_manufacturing_calculates_observed_quality_and_output(self):
        frame = pd.DataFrame({
            "production_output": [90, 80], "production_target": [100, 100],
            "defect_count": [2, 3], "inspected_units": [100, 100],
            "downtime_minutes": [10, 5],
        })
        result = analyze_industry(frame, "Manufacturing")
        self.assertEqual(metric(result, "Production vs target"), "85.0%")
        self.assertEqual(metric(result, "Defect/reject share of inspected units"), "2.50%")
        self.assertNotIn("proves equipment failure", str(result).lower())

    def test_user_mapping_overrides_a_low_confidence_name(self):
        frame = pd.DataFrame({"amount": [10.0, 20.0], "units_sold": [1, 2]})
        inferred = analyze_industry(frame, "Retail")
        self.assertEqual(inferred["mappings"]["revenue"]["status"], "needs_review")
        self.assertNotIn("Recorded revenue", [item["label"] for item in inferred["kpis"]])
        corrected = analyze_industry(frame, "Retail", {"revenue": "amount"})
        self.assertEqual(corrected["mappings"]["revenue"]["status"], "confirmed")
        self.assertEqual(metric(corrected, "Recorded revenue"), "30.00")


if __name__ == "__main__":
    unittest.main()
