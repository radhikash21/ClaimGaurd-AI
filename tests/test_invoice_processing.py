import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from utils.invoice_processing import (
    clean_invoice_text,
    extract_invoice_details,
    extract_repair_items,
    extract_financial_totals,
    extract_invoice_total,
    validate_invoice_total,
    build_invoice_record,
)


class TestInvoiceProcessing(unittest.TestCase):

    def setUp(self):
        self.sample_pdf_path = Path(r"C:\Users\radhi\Downloads\claimgaurd_test_repair_invoice.pdf")
        self.sample_invoice_text = (
            "AUTOCARE MOTORS\n"
            "123 Service Road, Mathura, Uttar Pradesh - 281001\n"
            "Phone: +91 98765 43210 | Email: service@autocare.in\n"
            "MECHANIC REPAIR INVOICE\n"
            "Invoice No.:\n"
            "AC/2026/1187\n"
            "Customer:\n"
            "Demo Customer\n"
            "Date:\n"
            "10-11-2026\n"
            "Contact:\n"
            "9876543210\n"
            "Vehicle No.:\n"
            "UP85BK7321\n"
            "Make/Model:\n"
            "Hyundai Verna\n"
            "S.No.\n"
            "Description of Work\n"
            "Qty\n"
            "Rate (Rs.)\n"
            "Amount (Rs.)\n"
            "1\n"
            "Front Bumper Repair & Painting\n"
            "1\n"
            "3,000\n"
            "3,000\n"
            "2\n"
            "Right Headlight Replacement\n"
            "1\n"
            "5,500\n"
            "5,500\n"
            "3\n"
            "Right Fender Dent Repair\n"
            "1\n"
            "2,500\n"
            "2,500\n"
            "4\n"
            "Labour Charges\n"
            "1\n"
            "1,500\n"
            "1,500\n"
            "Subtotal\n"
            "12,500\n"
            "GST (18%)\n"
            "2,250\n"
            "Grand Total\n"
            "14,750\n"
            "Payment Mode: UPI     Status: Paid\n"
        )

    def test_sample_pdf_build_invoice_record(self):
        """Test full extraction pipeline on the actual test invoice PDF."""
        if not self.sample_pdf_path.exists():
            self.skipTest(f"Test invoice not found at {self.sample_pdf_path}")

        try:
            record = build_invoice_record(self.sample_pdf_path)
        except Exception as e:
            err_msg = str(e)
            if "Permission denied" in err_msg or "cannot open" in err_msg or "Failed to open file" in err_msg:
                self.skipTest(f"External file read restricted in current environment: {e}")
            raise

        # Extraction method
        self.assertEqual(record["extraction_method"], "Digital PDF")

        # Metadata extraction
        details = record["invoice_details"]
        self.assertEqual(details["invoice_number"], "AC/2026/1187")
        self.assertEqual(details["date"], "10-11-2026")
        self.assertEqual(details["registration"], "UP85BK7321")
        self.assertEqual(details["vehicle"], "Hyundai Verna")
        self.assertEqual(details["customer_name"], "Demo Customer")
        self.assertEqual(details["workshop_name"], "AUTOCARE MOTORS")

        # Line items extraction
        items = record["repair_items"]
        self.assertEqual(len(items), 4, f"Expected 4 items, got: {items}")

        self.assertEqual(items[0]["description"], "Front Bumper Repair & Painting")
        self.assertEqual(items[0]["amount"], 3000.0)

        self.assertEqual(items[1]["description"], "Right Headlight Replacement")
        self.assertEqual(items[1]["amount"], 5500.0)

        self.assertEqual(items[2]["description"], "Right Fender Dent Repair")
        self.assertEqual(items[2]["amount"], 2500.0)

        self.assertEqual(items[3]["description"], "Labour Charges")
        self.assertEqual(items[3]["amount"], 1500.0)

        # Financial totals extraction
        totals = record["financial_totals"]
        self.assertEqual(totals["subtotal"], 12500.0)
        self.assertEqual(totals["tax_amount"], 2250.0)
        self.assertEqual(totals["tax_rate"], 18.0)
        self.assertEqual(totals["grand_total"], 14750.0)

        # Financial reconciliation
        val = record["total_validation"]
        self.assertTrue(val["matches"], f"Validation failed: {val['message']}")
        self.assertEqual(val["calculated_total"], 14750.0)
        self.assertEqual(val["stated_total"], 14750.0)
        self.assertEqual(val["items_total"], 12500.0)
        self.assertIn("Invoice fully reconciled", val["message"])

    def test_sample_text_pipeline_direct(self):
        """Test extraction pipeline logic directly on the sample invoice text stream."""
        cleaned = clean_invoice_text(self.sample_invoice_text)

        details = extract_invoice_details(cleaned)
        self.assertEqual(details["invoice_number"], "AC/2026/1187")
        self.assertEqual(details["date"], "10-11-2026")
        self.assertEqual(details["registration"], "UP85BK7321")
        self.assertEqual(details["vehicle"], "Hyundai Verna")
        self.assertEqual(details["customer_name"], "Demo Customer")
        self.assertEqual(details["workshop_name"], "AUTOCARE MOTORS")

        items = extract_repair_items(cleaned)
        self.assertEqual(len(items), 4)
        self.assertEqual(items[0]["description"], "Front Bumper Repair & Painting")
        self.assertEqual(items[0]["amount"], 3000.0)
        self.assertEqual(items[1]["description"], "Right Headlight Replacement")
        self.assertEqual(items[1]["amount"], 5500.0)
        self.assertEqual(items[2]["description"], "Right Fender Dent Repair")
        self.assertEqual(items[2]["amount"], 2500.0)
        self.assertEqual(items[3]["description"], "Labour Charges")
        self.assertEqual(items[3]["amount"], 1500.0)

        totals = extract_financial_totals(cleaned)
        self.assertEqual(totals["subtotal"], 12500.0)
        self.assertEqual(totals["tax_amount"], 2250.0)
        self.assertEqual(totals["tax_rate"], 18.0)
        self.assertEqual(totals["grand_total"], 14750.0)

        val = validate_invoice_total(items, totals["grand_total"], totals=totals)
        self.assertTrue(val["matches"])
        self.assertEqual(val["calculated_total"], 14750.0)
        self.assertEqual(val["stated_total"], 14750.0)
        self.assertEqual(val["items_total"], 12500.0)

    def test_single_line_fallback_format(self):
        """Test fallback extraction on single-line receipt formatted text."""
        single_line_invoice = (
            "AUTO WORKSHOP\n"
            "Invoice No: INV-9901\n"
            "Date: 15/08/2026\n"
            "Registration: DL01AB1234\n"
            "Vehicle: Honda City\n"
            "1. Front Bumper Painting Rs. 4000\n"
            "2. Windshield Glass Replacement Rs. 6500\n"
            "Total Amount: Rs. 10500\n"
        )
        cleaned = clean_invoice_text(single_line_invoice)
        details = extract_invoice_details(cleaned)
        items = extract_repair_items(cleaned)
        totals = extract_financial_totals(cleaned)
        val = validate_invoice_total(items, totals["grand_total"], totals=totals)

        self.assertEqual(details["invoice_number"], "INV-9901")
        self.assertEqual(details["registration"], "DL01AB1234")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["amount"], 4000.0)
        self.assertEqual(items[1]["amount"], 6500.0)
        self.assertTrue(val["matches"])
        self.assertEqual(val["calculated_total"], 10500.0)

    def test_arithmetic_discrepancy_tamper_detection(self):
        """Test that fraudulent or mathematical total mismatch is detected."""
        tampered_totals = {
            "subtotal": 12500.0,
            "tax_amount": 2250.0,
            "tax_rate": 18.0,
            "grand_total": 16750.0  # ₹2,000 inflated
        }
        items = [
            {"description": "Front Bumper Repair & Painting", "amount": 3000.0},
            {"description": "Right Headlight Replacement", "amount": 5500.0},
            {"description": "Right Fender Dent Repair", "amount": 2500.0},
            {"description": "Labour Charges", "amount": 1500.0}
        ]
        val = validate_invoice_total(items, tampered_totals["grand_total"], totals=tampered_totals)

        self.assertFalse(val["matches"])
        self.assertEqual(val["calculated_total"], 14750.0)
        self.assertEqual(val["stated_total"], 16750.0)
        self.assertIn("Tax calculation discrepancy", val["message"])
        self.assertIn("variance: ₹-2,000.00", val["message"])

    def test_backward_compatibility_validate_invoice_total(self):
        """Test validate_invoice_total when called with traditional 2-argument signature."""
        items = [
            {"description": "Repair Item 1", "amount": 2000.0},
            {"description": "Repair Item 2", "amount": 3000.0}
        ]
        # Match case
        val_match = validate_invoice_total(items, 5000.0)
        self.assertTrue(val_match["matches"])
        self.assertEqual(val_match["calculated_total"], 5000.0)

        # Mismatch case
        val_mismatch = validate_invoice_total(items, 6000.0)
        self.assertFalse(val_mismatch["matches"])
        self.assertEqual(val_mismatch["calculated_total"], 5000.0)
        self.assertEqual(val_mismatch["stated_total"], 6000.0)


if __name__ == "__main__":
    unittest.main()
