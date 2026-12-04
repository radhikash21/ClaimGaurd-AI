import sys
import unittest
import json
import numpy as np
from PIL import Image
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from utils.claim_audit import (
    DAMAGE_TERM_MAPPING,
    STATUS_CATEGORY_CONSISTENT,
    STATUS_MANUAL_REVIEW,
    STATUS_PART_NEUTRAL,
    STATUS_SERVICE,
    compare_repairs_with_damage,
    find_unbilled_damages,
    calculate_claim_risk,
    generate_audit_report,
    summarize_damage_repair_coverage,
)


class TestClaimAudit(unittest.TestCase):

    def test_part_names_do_not_verify_damage(self):
        """A detected category must not verify a named bumper, fender, door, or lamp."""
        repairs = [
            {"description": "Front Bumper Repair", "amount": 3000.0},
            {"description": "Right Fender Repair", "amount": 2500.0},
            {"description": "Door Replacement", "amount": 4000.0},
            {"description": "Headlight Replacement", "amount": 1800.0},
            {"description": "Tire Replacement", "amount": 2200.0},
        ]
        detected = ["dent", "scratch", "crack", "lamp broken", "tire flat"]
        comp = compare_repairs_with_damage(repairs, detected)

        for item in comp:
            self.assertEqual(item["status"], STATUS_PART_NEUTRAL, item["repair_description"])
            self.assertEqual(item["related_detected_damages"], [])
            self.assertEqual(item["finding_type"], "part_named_neutral")

    def test_dent_repair_is_category_consistent_without_location(self):
        """A named dent plus a detected dent is category consistency only."""
        repairs = [
            {"description": "Dent repair", "amount": 1500.0},
            {"description": "Right Fender Dent Repair", "amount": 2500.0},
        ]
        detected = ["dent", "scratch"]
        comp = compare_repairs_with_damage(repairs, detected)

        for item in comp:
            self.assertEqual(item["status"], STATUS_CATEGORY_CONSISTENT)
            self.assertEqual(item["related_detected_damages"], ["dent"])
            self.assertNotIn("fender", item["status"].lower())
            self.assertNotIn("bumper", item["status"].lower())

    def test_damage_terms_matching(self):
        """Explicit damage words may agree with a detected category. Parts stay unverified."""
        repairs = [
            {"description": "Dent Beating & Alignment", "amount": 2000.0},
            {"description": "Scratch Removal and Buffing", "amount": 1200.0},
            {"description": "Crack Welding on Bumper", "amount": 1800.0},
            {"description": "Glass Shatter Clean and Replace", "amount": 4500.0},
        ]
        detected = ["dent", "scratch", "crack", "glass shatter"]
        comp = compare_repairs_with_damage(repairs, detected)

        expected = ["dent", "scratch", "crack", "glass shatter"]
        for item, category in zip(comp, expected):
            self.assertEqual(item["status"], STATUS_CATEGORY_CONSISTENT, item["repair_description"])
            self.assertEqual(item["related_detected_damages"], [category])

    def test_paint_does_not_match_scratch(self):
        """Paint and painting are not scratch evidence."""
        repairs = [
            {"description": "Front Bumper Painting", "amount": 3000.0},
            {"description": "Full Repaint", "amount": 2000.0},
            {"description": "Paint and polish", "amount": 800.0},
        ]
        detected = ["scratch", "dent"]
        comp = compare_repairs_with_damage(repairs, detected)

        self.assertEqual(comp[0]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp[0]["related_detected_damages"], [])
        self.assertEqual(comp[1]["status"], STATUS_MANUAL_REVIEW)
        self.assertEqual(comp[2]["status"], STATUS_MANUAL_REVIEW)
        for item in comp:
            self.assertNotIn("scratch", item["related_detected_damages"])
            self.assertNotIn("paint", DAMAGE_TERM_MAPPING)
            self.assertNotIn("painting", DAMAGE_TERM_MAPPING)

    def test_labour_charges_classification(self):
        """Verify labour charges receive separate review status without mismatch penalties."""
        repairs = [
            {"description": "Labour Charges", "amount": 1500.0},
            {"description": "General Labor - Fitting", "amount": 800.0},
        ]
        detected = ["dent"]
        comp = compare_repairs_with_damage(repairs, detected)

        for item in comp:
            self.assertEqual(item["status"], STATUS_SERVICE)
            self.assertEqual(item["related_detected_damages"], [])

        # Check risk score: labour should not produce unmatched repair penalties
        total_val = {"stated_total": 2300.0, "calculated_total": 2300.0, "matches": True}
        risk = calculate_claim_risk(total_val, comp, unbilled_damages=[])
        self.assertEqual(risk["risk_score"], 0)
        self.assertEqual(risk["priority"], "Low")

    def test_unrelated_repairs_and_categories_not_mentioned(self):
        """Unrelated mechanical lines stay manual. Part paint lines stay neutral."""
        repairs = [
            {"description": "Front Bumper Painting", "amount": 3000.0},
            {"description": "Engine Oil Replacement", "amount": 2500.0},
        ]
        detected = ["dent", "lamp broken"]

        comp = compare_repairs_with_damage(repairs, detected)
        self.assertEqual(comp[0]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp[1]["status"], STATUS_MANUAL_REVIEW)

        not_mentioned = find_unbilled_damages(detected, comp)
        self.assertEqual(not_mentioned, ["dent", "lamp broken"])

        total_val = {"stated_total": 5500.0, "calculated_total": 5500.0, "matches": True}
        risk = calculate_claim_risk(total_val, comp, not_mentioned)

        # 10 for engine oil. Categories not mentioned stay visible and add 0.
        self.assertEqual(risk["risk_score"], 10)
        self.assertEqual(risk["priority"], "Low")
        self.assertEqual(len(risk["reasons"]), 2)
        combined = " ".join(risk["reasons"]).lower()
        self.assertIn("not mentioned in invoice", combined)
        self.assertIn("(+0)", combined)
        self.assertNotIn("unbilled", combined)
        self.assertNotIn("fraud", combined)

    def test_substring_word_boundary_isolation(self):
        """Verify that partial substrings inside unrelated words do not trigger false component matches."""
        repairs = [
            {"description": "Hose clamp replacement", "amount": 250.0},      # clamp contains 'lamp'
            {"description": "Cabin air filter indoor", "amount": 400.0},     # indoor contains 'door'
            {"description": "Interior trim fastener clip", "amount": 150.0}, # trim contains 'rim'
        ]
        detected = ["lamp broken", "dent", "scratch", "crack"]
        comp = compare_repairs_with_damage(repairs, detected)

        for item in comp:
            self.assertEqual(
                item["status"],
                STATUS_MANUAL_REVIEW,
                f"Substring falsely matched for: {item['repair_description']}"
            )
            self.assertEqual(item["related_detected_damages"], [])

    def test_embedded_damage_words_do_not_match(self):
        """Damage terms must match whole words, including indent versus dent."""
        repairs = [
            {"description": "Indent adjustment", "amount": 100.0},
            {"description": "Unscratched trim fitment", "amount": 150.0},
        ]
        detected = ["dent", "scratch", "crack"]
        comp = compare_repairs_with_damage(repairs, detected)

        for item in comp:
            self.assertEqual(item["status"], STATUS_MANUAL_REVIEW)
            self.assertEqual(item["related_detected_damages"], [])

    def test_ambiguous_panel_differentiation(self):
        """Verify that electrical/interior panels are excluded while body panels match properly."""
        interior_electrical = [
            {"description": "Instrument Panel Assembly", "amount": 4500.0},
            {"description": "Electrical Fuse Panel Replacement", "amount": 1200.0},
            {"description": "Control Panel Switch Unit", "amount": 800.0},
        ]
        body_panels = [
            {"description": "Rear Quarter Panel Repair", "amount": 3500.0},
            {"description": "Body Panel Dent Beating", "amount": 2200.0},
        ]
        detected = ["dent", "scratch", "crack"]

        comp_interior = compare_repairs_with_damage(interior_electrical, detected)
        for item in comp_interior:
            self.assertEqual(
                item["status"],
                STATUS_MANUAL_REVIEW,
                f"Non-body panel falsely treated as body work: {item['repair_description']}"
            )
            self.assertEqual(item["related_detected_damages"], [])

        comp_body = compare_repairs_with_damage(body_panels, detected)
        self.assertEqual(comp_body[0]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp_body[0]["related_detected_damages"], [])
        self.assertEqual(comp_body[1]["status"], STATUS_CATEGORY_CONSISTENT)
        self.assertEqual(comp_body[1]["related_detected_damages"], ["dent"])

    def test_zero_damage_detections_scenario(self):
        """Test clean vehicle photo scenario with 0 detections."""
        repairs = [
            {"description": "Front Bumper Painting", "amount": 3000.0},
            {"description": "Labour Charges", "amount": 1500.0},
        ]
        detected = []  # No damage detected

        comp = compare_repairs_with_damage(repairs, detected)
        self.assertEqual(comp[0]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp[1]["status"], STATUS_SERVICE)

        unbilled = find_unbilled_damages(detected, comp)
        self.assertEqual(unbilled, [])

        total_val = {"stated_total": 4500.0, "calculated_total": 4500.0, "matches": True}
        risk = calculate_claim_risk(total_val, comp, unbilled)
        self.assertEqual(risk["risk_score"], 0)
        self.assertEqual(risk["priority"], "Low")

    def test_all_labour_invoice_scenario(self):
        """Test scenario where an invoice contains solely labour/service charges."""
        repairs = [
            {"description": "Body Shop Labour", "amount": 2000.0},
            {"description": "Mechanical Inspection Charge", "amount": 1000.0},
        ]
        detected = ["dent", "scratch"]  # Photos show damage, but invoice only bills labour

        comp = compare_repairs_with_damage(repairs, detected)
        for item in comp:
            self.assertEqual(item["status"], STATUS_SERVICE)

        unbilled = find_unbilled_damages(detected, comp)
        self.assertEqual(unbilled, ["dent", "scratch"])

        total_val = {"stated_total": 3000.0, "calculated_total": 3000.0, "matches": True}
        risk = calculate_claim_risk(total_val, comp, unbilled)
        self.assertEqual(risk["risk_score"], 0)
        self.assertEqual(risk["priority"], "Low")
        self.assertIn("not mentioned in invoice", " ".join(risk["reasons"]).lower())
        self.assertIn("(+0)", risk["reasons"][0])

    def test_categories_not_mentioned_add_no_points(self):
        """Detected categories absent from the invoice stay visible and score 0."""
        repairs = [{"description": "Labour Charges", "amount": 1000.0}]
        detected = ["dent", "scratch", "crack", "glass shatter"]

        comp = compare_repairs_with_damage(repairs, detected)
        unbilled = find_unbilled_damages(detected, comp)
        self.assertEqual(len(unbilled), 4)

        total_val = {"stated_total": 1000.0, "calculated_total": 1000.0, "matches": True}
        risk = calculate_claim_risk(total_val, comp, unbilled)

        self.assertEqual(risk["risk_score"], 0)
        self.assertEqual(risk["priority"], "Low")
        self.assertEqual(risk["score_breakdown"][0]["points"], 0)
        self.assertIn("(+0)", risk["reasons"][0])

    def test_named_category_missing_from_photos_is_manual_review(self):
        """A dent line with no detected dent is manual review, not part confirmation."""
        repairs = [{"description": "Dent repair", "amount": 1500.0}]
        comp = compare_repairs_with_damage(repairs, detected_damages=[])
        self.assertEqual(comp[0]["status"], STATUS_MANUAL_REVIEW)
        self.assertEqual(comp[0]["related_detected_damages"], [])

        risk = calculate_claim_risk(
            {"stated_total": 1500.0, "calculated_total": 1500.0, "matches": True},
            comp,
            unbilled_damages=[],
        )
        self.assertEqual(risk["risk_score"], 10)

    def test_total_verification_distinguishes_match_mismatch_and_unverified(self):
        """A missing total is unverified and scores below a real numerical mismatch."""
        empty = []
        matched = calculate_claim_risk(
            {"stated_total": 80.0, "calculated_total": 80.0, "matches": True},
            empty,
            [],
        )
        mismatch = calculate_claim_risk(
            {"stated_total": 100.0, "calculated_total": 80.0, "matches": False},
            empty,
            [],
        )
        unverified = calculate_claim_risk(
            {"stated_total": None, "calculated_total": 80.0, "matches": False},
            empty,
            [],
        )

        self.assertEqual(matched["total_verification"], "matched")
        self.assertEqual(matched["risk_score"], 0)
        self.assertEqual(mismatch["total_verification"], "mismatch")
        self.assertEqual(mismatch["risk_score"], 30)
        self.assertEqual(mismatch["priority"], "Medium")
        self.assertEqual(unverified["total_verification"], "unverified")
        self.assertEqual(unverified["risk_score"], 15)
        self.assertLess(unverified["risk_score"], mismatch["risk_score"])

        unverified_text = " ".join(unverified["reasons"]).lower()
        self.assertIn("not a numerical mismatch", unverified_text)
        self.assertNotIn("fraud", unverified_text)
        mismatch_text = " ".join(mismatch["reasons"]).lower()
        self.assertIn("numerical mismatch", mismatch_text)
        self.assertNotIn("unverified", mismatch_text)

    def test_score_is_review_priority_index_not_fraud_probability(self):
        risk = calculate_claim_risk(
            {"stated_total": 10.0, "calculated_total": 10.0, "matches": True},
            [],
            [],
        )
        self.assertEqual(risk["score_name"], "Claim Review Priority Index")
        self.assertNotIn("is_fraud_probability", risk)
        self.assertIn("not a fraud probability", risk["interpretation"].lower())
        self.assertEqual(risk["reasons"], [])

    def test_generate_audit_report_labels(self):
        report = generate_audit_report(
            {
                "invoice_details": {"invoice_number": "INV-1"},
                "repair_items": [
                    {"description": "Front Bumper Repair", "amount": 3000.0},
                    {"description": "Engine Oil Replacement", "amount": 500.0},
                ],
                "total_validation": {
                    "stated_total": None,
                    "calculated_total": 3500.0,
                    "matches": False,
                },
            },
            {"detected_damages": ["dent"]},
        )

        self.assertIsNone(report["total_matches"])
        self.assertEqual(report["total_verification"], "unverified")
        self.assertEqual(report["unbilled_damages"], ["dent"])
        self.assertEqual(report["unbilled_damages_label"], "Not mentioned in invoice")
        self.assertEqual(report["repair_comparison"][0]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(report["repair_comparison"][1]["status"], STATUS_MANUAL_REVIEW)
        self.assertEqual(
            report["risk_assessment"]["score_name"],
            "Claim Review Priority Index",
        )
        self.assertNotIn("is_fraud_probability", report["risk_assessment"])
        self.assertIn("not a fraud probability", report["disclaimer"].lower())
        self.assertIn("not mentioned", report["disclaimer"].lower())
        # Unverified total 15 + manual review 10. Dent not mentioned adds 0.
        self.assertEqual(report["risk_assessment"]["risk_score"], 25)
        not_mentioned = [
            item for item in report["risk_assessment"]["score_breakdown"]
            if item["factor"] == "categories_not_mentioned"
        ]
        self.assertEqual(not_mentioned, [{"factor": "categories_not_mentioned", "points": 0}])

    def test_related_part_repairs_exclude_categories_from_unmentioned_summary(self):
        """Headlight and windshield replacements relate to lamp/glass damage without verifying it."""
        invoice_record = {
            "invoice_details": {"invoice_number": "INV-202"},
            "repair_items": [
                {"description": "Front Bumper Dent Repair", "amount": 3500.0},
                {"description": "Side Door Scratch Removal", "amount": 2500.0},
                {"description": "Right Headlight Replacement", "amount": 4200.0},
                {"description": "Windshield Glass Replacement", "amount": 6800.0},
                {"description": "Labour Charges", "amount": 1500.0},
            ],
            "total_validation": {
                "stated_total": 18500.0,
                "calculated_total": 18500.0,
                "matches": True,
            },
        }
        damage_result = {
            "detected_damages": ["dent", "scratch", "lamp broken", "glass shatter"],
        }

        report = generate_audit_report(invoice_record, damage_result)
        comp = report["repair_comparison"]

        # Explicit damage-category matches stay separate from part-neutral items.
        self.assertEqual(comp[0]["status"], STATUS_CATEGORY_CONSISTENT)
        self.assertEqual(comp[0]["related_detected_damages"], ["dent"])
        self.assertEqual(comp[0]["related_part_damages"], [])

        self.assertEqual(comp[1]["status"], STATUS_CATEGORY_CONSISTENT)
        self.assertEqual(comp[1]["related_detected_damages"], ["scratch"])
        self.assertEqual(comp[1]["related_part_damages"], [])

        # Headlight and windshield lines remain part-neutral, not explicit category matches.
        self.assertEqual(comp[2]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp[2]["related_detected_damages"], [])
        self.assertEqual(comp[2]["related_part_damages"], ["lamp broken"])

        self.assertEqual(comp[3]["status"], STATUS_PART_NEUTRAL)
        self.assertEqual(comp[3]["related_detected_damages"], [])
        self.assertEqual(comp[3]["related_part_damages"], ["glass shatter"])

        self.assertEqual(comp[4]["status"], STATUS_SERVICE)

        # Neither lamp broken nor glass shatter may appear under missing/unmentioned damages.
        self.assertEqual(report["unbilled_damages"], [])
        self.assertEqual(report["related_part_damages"], ["glass shatter", "lamp broken"])

        summary = report["damage_audit_summary"]
        self.assertEqual(
            [item["damage_category"] for item in summary["explicit_damage_matches"]],
            ["dent", "scratch"],
        )
        self.assertEqual(
            [item["damage_category"] for item in summary["related_part_repairs"]],
            ["glass shatter", "lamp broken"],
        )
        self.assertEqual(summary["no_related_repair_found"], [])

        # Zero points added for informational related-part categories.
        self.assertEqual(report["risk_assessment"]["risk_score"], 0)
        self.assertEqual(report["risk_assessment"]["priority"], "Low")
        self.assertEqual(
            report["risk_assessment"]["score_breakdown"],
            [{"factor": "related_part_repairs", "points": 0}],
        )

    def test_genuinely_unmentioned_damage_reported_separately_from_related_repairs(self):
        """Genuinely unmentioned categories remain listed while related repairs are excluded."""
        invoice_record = {
            "invoice_details": {"invoice_number": "INV-203"},
            "repair_items": [
                {"description": "Rear Tail Lamp Assembly", "amount": 2800.0},
                {"description": "Driver Door Glass Replacement", "amount": 3200.0},
                {"description": "Dent Beating Work", "amount": 1800.0},
            ],
            "total_validation": {
                "stated_total": 7800.0,
                "calculated_total": 7800.0,
                "matches": True,
            },
        }
        damage_result = {
            "detected_damages": ["dent", "lamp broken", "glass shatter", "crack"],
        }

        report = generate_audit_report(invoice_record, damage_result)
        summary = report["damage_audit_summary"]

        self.assertEqual(
            [item["damage_category"] for item in summary["explicit_damage_matches"]],
            ["dent"],
        )
        self.assertEqual(
            [item["damage_category"] for item in summary["related_part_repairs"]],
            ["glass shatter", "lamp broken"],
        )
        self.assertEqual(summary["no_related_repair_found"], ["crack"])
        self.assertEqual(report["unbilled_damages"], ["crack"])
        self.assertEqual(report["risk_assessment"]["risk_score"], 0)
        factors = [item["factor"] for item in report["risk_assessment"]["score_breakdown"]]
        self.assertEqual(factors, ["related_part_repairs", "categories_not_mentioned"])
        self.assertTrue(all(item["points"] == 0 for item in report["risk_assessment"]["score_breakdown"]))

    def test_non_damage_consumable_and_interior_lines_not_treated_as_related_glass_or_lamp(self):
        """Wiper blades, check-engine lights, window switches, and wheel alignment are excluded."""
        repairs = [
            {"description": "Windshield Wiper Blade Replacement", "amount": 600.0},
            {"description": "Check Engine Light Diagnostics", "amount": 900.0},
            {"description": "Power Window Switch Replacement", "amount": 1100.0},
            {"description": "Wheel Alignment and Balancing", "amount": 1000.0},
        ]
        detected = ["glass shatter", "lamp broken", "tire flat"]

        comp = compare_repairs_with_damage(repairs, detected)
        summary = summarize_damage_repair_coverage(detected, comp)

        for item in comp:
            self.assertEqual(item["related_detected_damages"], [])
            self.assertEqual(item["related_part_damages"], [])
        self.assertEqual(summary["related_part_repairs"], [])
        self.assertEqual(summary["no_related_repair_found"], ["glass shatter", "lamp broken", "tire flat"])


class TestDamageDetection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from utils.damage_detection import load_damage_model

        model_path = APP_DIR / "models" / "cardd_yolov8n_seg_final.pt"
        cls.model = load_damage_model(str(model_path), device="cpu")

    def test_detect_vehicle_damage_output_structure(self):
        """Verify detect_vehicle_damage returns all required fields and an annotated PIL image."""
        from utils.damage_detection import detect_vehicle_damage

        test_img = Image.new("RGB", (640, 480), color=(100, 100, 100))
        result = detect_vehicle_damage(self.model, test_img, confidence=0.25)

        # Verify existing keys preserved
        expected_keys = [
            "image_width", "image_height", "total_image_pixels",
            "detections", "detected_damages", "combined_damage_pixels",
            "combined_damage_percentage", "annotated_image", "annotated_array"
        ]
        for key in expected_keys:
            self.assertIn(key, result, f"Missing key: {key}")

        self.assertEqual(result["image_width"], 640)
        self.assertEqual(result["image_height"], 480)
        self.assertEqual(result["total_image_pixels"], 640 * 480)
        self.assertIsInstance(result["detections"], list)
        self.assertIsInstance(result["detected_damages"], list)

        # Verify annotated segmentation image output
        self.assertIsInstance(result["annotated_image"], Image.Image)
        self.assertEqual(result["annotated_image"].size, (640, 480))
        self.assertEqual(result["annotated_image"].mode, "RGB")
        self.assertIsInstance(result["annotated_array"], np.ndarray)

    def test_json_serialization_safety_excluding_pil_and_numpy(self):
        """Verify that sanitized detection payloads serialize to JSON without Image TypeError."""
        from utils.damage_detection import detect_vehicle_damage

        test_img = Image.new("RGB", (640, 480), color=(120, 120, 120))
        result = detect_vehicle_damage(self.model, test_img, confidence=0.25)

        # Sanitize detection result for export (exclude PIL.Image and np.ndarray)
        sanitized_photograph_result = {
            "image_name": "test_photo.jpg",
            "image_width": result["image_width"],
            "image_height": result["image_height"],
            "total_image_pixels": result["total_image_pixels"],
            "detections": result["detections"],
            "detected_damages": result["detected_damages"],
            "combined_damage_pixels": result["combined_damage_pixels"],
            "combined_damage_percentage": result["combined_damage_percentage"],
        }

        complete_audit_report = {
            "invoice_details": {"invoice_number": "TEST-100", "date": "10-11-2026"},
            "invoice_total": 14750.0,
            "calculated_total": 14750.0,
            "total_matches": True,
            "detected_damages": result["detected_damages"],
            "repair_comparison": [],
            "unbilled_damages": [],
            "risk_assessment": {"risk_score": 10, "priority": "Low", "reasons": []},
            "disclaimer": "Preliminary automated audit.",
            "photograph_results": [sanitized_photograph_result]
        }

        # Must not raise TypeError
        try:
            dumped = json.dumps(complete_audit_report, indent=4, ensure_ascii=False)
            self.assertTrue(len(dumped) > 100)
            parsed = json.loads(dumped)
            self.assertEqual(parsed["invoice_total"], 14750.0)
        except TypeError as e:
            self.fail(f"json.dumps failed with TypeError: {e}")


if __name__ == "__main__":
    unittest.main()
