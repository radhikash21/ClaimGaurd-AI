import re
import pymupdf
from pathlib import Path


# Initialize OCR engine only when needed
_ocr_engine = None


def get_ocr_engine():
    global _ocr_engine

    if _ocr_engine is None:
        from paddleocr import PaddleOCR
        _ocr_engine = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False
        )

    return _ocr_engine


def extract_pdf_text(pdf_path):
    """Extract text directly from a digital PDF."""

    document = pymupdf.open(pdf_path)

    pages = []

    for page in document:
        pages.append(page.get_text())

    document.close()

    return "\n".join(pages).strip()


def extract_ocr_text(pdf_path):
    """Extract text from scanned PDF pages using OCR."""

    import numpy as np

    document = pymupdf.open(pdf_path)
    ocr = get_ocr_engine()

    extracted_pages = []

    for page in document:
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            alpha=False
        )

        image = np.frombuffer(
            pix.samples,
            dtype=np.uint8
        ).reshape(
            pix.height,
            pix.width,
            pix.n
        )

        result = ocr.predict(image)

        for page_result in result:
            data = page_result.json

            if callable(data):
                data = data()

            if isinstance(data, dict):
                res = data.get("res", data)
                texts = res.get("rec_texts", [])

                extracted_pages.extend(texts)

    document.close()

    return "\n".join(extracted_pages).strip()


def clean_invoice_text(text):
    """Normalize extracted invoice text and corrupted currency symbols."""

    text = text.replace("â‚¹", "Rs.")

    # PyMuPDF can extract the rupee symbol as uppercase I before an amount.
    text = re.sub(r"(?<![A-Za-z])I(?=\s*\d)", "Rs. ", text)

    text = text.replace(",", "")
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def process_invoice(pdf_path):
    """Use direct extraction first, then OCR if necessary."""

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Invoice not found: {pdf_path}"
        )

    text = extract_pdf_text(pdf_path)

    if len(text.strip()) < 20:
        text = extract_ocr_text(pdf_path)
        extraction_method = "OCR"
    else:
        extraction_method = "Digital PDF"

    return {
        "file_name": pdf_path.name,
        "extraction_method": extraction_method,
        "raw_text": text,
        "cleaned_text": clean_invoice_text(text)
    }


def extract_invoice_details(text):
    """
    Extract structured invoice metadata.
    Handles both single-line and multiline label-value formatting.
    """

    details = {}

    # 1. Invoice Number
    inv_match = re.search(
        r"(?:Invoice\s*(?:No\.?|Number|#)|Bill\s*(?:No\.?|Number))\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        text,
        re.IGNORECASE
    )
    details["invoice_number"] = inv_match.group(1).strip() if inv_match else None

    # 2. Date
    date_match = re.search(
        r"Date\s*[:\-]?\s*([0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4})",
        text,
        re.IGNORECASE
    )
    details["date"] = date_match.group(1).strip() if date_match else None

    # 3. Vehicle Registration / Vehicle Number
    reg_match = re.search(
        r"(?:Vehicle\s*No\.?|Registration\s*(?:No\.?)?|Regn?\s*No\.?|Car\s*No\.?)\s*[:\-]?\s*([A-Z0-9\-]+)",
        text,
        re.IGNORECASE
    )
    details["registration"] = reg_match.group(1).strip() if reg_match else None

    # 4. Vehicle Make / Model (avoids false-matching 'Vehicle No.:')
    veh_match = re.search(
        r"(?:Make\s*/\s*Model|Make\s+Model|Model|Vehicle\s+Model|Vehicle(?!\s*No))\s*[:\-]?\s*([^\n\r]+)",
        text,
        re.IGNORECASE
    )
    details["vehicle"] = veh_match.group(1).strip() if veh_match else None

    # 5. Customer Name (optional metadata)
    cust_match = re.search(
        r"Customer(?:\s*Name)?\s*[:\-]?\s*([^\n\r]+)",
        text,
        re.IGNORECASE
    )
    details["customer_name"] = cust_match.group(1).strip() if cust_match else None

    # 6. Workshop / Repair Center Name (first non-empty line)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    details["workshop_name"] = lines[0] if lines else None

    return details


def extract_repair_items(text):
    """
    Extract repair descriptions and amounts.
    Supports both multiline sequential PDF table columns and single-line item formats.
    """

    items = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    stop_words = [
        "subtotal", "sub total", "grand total", "total amount", "total payable",
        "net payable", "total", "gst", "cgst", "sgst", "igst", "tax",
        "terms & conditions", "terms and conditions", "authorized signatory",
        "payment mode", "status:"
    ]

    def is_stop_line(candidate):
        cand_lower = candidate.lower()
        return any(cand_lower.startswith(sw) or cand_lower == sw for sw in stop_words)

    # Strategy 1: Single-line row patterns
    # e.g., '1. Front Bumper Repair Rs. 3000' or '1 Front Bumper Repair 1 3000 3000'
    single_line_items = []
    single_pattern = re.compile(
        r"^\s*(\d+)[\.\)]?\s+"
        r"([A-Za-z][^\d\n]+?)"
        r"(?:\s+(?:Rs\.?|INR|₹)\s*|\s+)"
        r"(?:(?:\d+(?:\.\d{1,2})?\s+){0,3})"
        r"(\d+(?:\.\d{1,2})?)\s*$",
        re.IGNORECASE
    )

    for line in lines:
        if is_stop_line(line):
            continue
        cleaned_line = line.replace(",", "")
        match = single_pattern.match(cleaned_line)
        if match:
            desc = match.group(2).strip()
            amount = float(match.group(3))
            if not any(header in desc.lower() for header in ["s.no", "description", "rate", "qty", "amount"]):
                single_line_items.append({
                    "description": desc,
                    "amount": amount
                })

    # Strategy 2: Multiline sequential / tabular layout (PyMuPDF vertical column flow)
    start_idx = 0
    for idx, line in enumerate(lines):
        if re.search(
            r"^(?:s\.?\s*no\.?|description\s+of\s+(?:work|repair\s*/\s*service)|item\s+description|particulars)$",
            line.strip(),
            re.IGNORECASE
        ):
            start_idx = idx + 1
            break

    i = start_idx
    while i < len(lines):
        line = lines[i]
        if is_stop_line(line):
            break

        # Check if line is an item index: '1', '2', '1.', '1)'
        idx_match = re.match(r"^(\d+)[\.\)]?$", line)
        if idx_match:
            item_num = int(idx_match.group(1))

            # Collect description lines until numeric token, next index, or stop word
            desc_parts = []
            j = i + 1
            while j < len(lines):
                candidate = lines[j]
                if is_stop_line(candidate):
                    break
                if re.match(r"^\d+[\.\)]?$", candidate) and int(re.match(r"^\d+", candidate).group(0)) == item_num + 1:
                    break
                cleaned_cand = candidate.replace(",", "").replace("Rs.", "").replace("INR", "").strip()
                if re.match(r"^\d+(?:\.\d+)?$", cleaned_cand):
                    break
                desc_parts.append(candidate)
                j += 1

            description = " ".join(desc_parts).strip()

            # Collect numeric tokens (Qty, Rate, Amount)
            numeric_tokens = []
            while j < len(lines):
                candidate = lines[j]
                if is_stop_line(candidate):
                    break
                if re.match(r"^\d+[\.\)]?$", candidate) and int(re.match(r"^\d+", candidate).group(0)) == item_num + 1:
                    break
                cleaned_cand = candidate.replace(",", "").replace("Rs.", "").replace("INR", "").strip()
                if re.match(r"^\d+(?:\.\d+)?$", cleaned_cand):
                    numeric_tokens.append(float(cleaned_cand))
                    j += 1
                else:
                    break

            if description and numeric_tokens:
                items.append({
                    "description": description,
                    "amount": numeric_tokens[-1]  # The line item total is the last numeric token in the row
                })
                i = j
                continue
        i += 1

    # Return multiline parsed items if found; otherwise fallback to single-line items
    return items if items else single_line_items


def extract_financial_totals(text):
    """
    Extract subtotal, tax/GST details, and grand total.
    """

    text_clean = text.replace("₹", "Rs.").replace(",", "")

    # 1. Subtotal
    subtotal = None
    sub_match = re.search(
        r"(?:Sub\s*Total|Subtotal|Total\s*Items|Net\s*Amount)\s*[:\-]?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:\.\d{1,2})?)",
        text_clean,
        re.IGNORECASE
    )
    if sub_match:
        subtotal = float(sub_match.group(1))

    # 2. Tax / GST
    tax_amount = 0.0
    tax_rate = None
    gst_match = re.search(
        r"(?:GST|IGST|CGST\s*\+\s*SGST|Tax)\s*(?:\(([0-9\.]+)%\))?\s*[:\-]?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:\.\d{1,2})?)",
        text_clean,
        re.IGNORECASE
    )
    if gst_match:
        if gst_match.group(1):
            tax_rate = float(gst_match.group(1))
        if gst_match.group(2):
            tax_amount = float(gst_match.group(2))

    # 3. Grand Total
    grand_total = None
    gt_patterns = [
        r"(?:Grand\s+Total|Net\s+Payable|Invoice\s+Total|Total\s+Payable)\s*[:\-]?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:\.\d{1,2})?)",
        r"(?:Total\s+Amount|Total)\s*[:\-]?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:\.\d{1,2})?)"
    ]

    for pattern in gt_patterns:
        matches = re.findall(pattern, text_clean, re.IGNORECASE)
        if matches:
            grand_total = float(matches[-1])
            break

    return {
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "tax_rate": tax_rate,
        "grand_total": grand_total
    }


def extract_invoice_total(text):
    """Extract the stated invoice total."""

    totals = extract_financial_totals(text)
    if totals.get("grand_total") is not None:
        return totals["grand_total"]

    # Fallback to direct regex search
    patterns = [
        r"(?:Grand\s+Total|Invoice\s+Total|Total\s+Amount|Net\s+Payable|Total)\s*[:\-]?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:\.\d{1,2})?)"
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return float(matches[-1])

    return None


def validate_invoice_total(items, stated_total, totals=None):
    """
    Validate repair items total against subtotal, taxes (GST), and stated grand total.
    Maintains complete backward-compatibility if totals dictionary is omitted.
    """

    items_total = round(
        sum(item["amount"] for item in items),
        2
    )

    if totals is None:
        totals = {}

    subtotal = totals.get("subtotal")
    tax_amount = totals.get("tax_amount", 0.0) or 0.0
    tax_rate = totals.get("tax_rate")
    grand_total = totals.get("grand_total", stated_total)

    if grand_total is None and subtotal is not None:
        grand_total = round(subtotal + tax_amount, 2)

    if grand_total is None:
        return {
            "calculated_total": items_total,
            "items_total": items_total,
            "subtotal": subtotal,
            "tax_amount": tax_amount,
            "tax_rate": tax_rate,
            "stated_total": None,
            "matches": False,
            "message": "Invoice total could not be extracted."
        }

    # Case 1: Subtotal and Grand Total are both identified
    if subtotal is not None:
        items_match_subtotal = abs(items_total - subtotal) < 0.05
        calculated_grand = round(subtotal + tax_amount, 2)
        grand_matches = abs(calculated_grand - grand_total) < 1.0

        if items_match_subtotal and grand_matches:
            tax_label = f" + GST ({tax_rate:g}%)" if tax_rate else (" + Tax" if tax_amount > 0 else "")
            return {
                "calculated_total": grand_total,
                "items_total": items_total,
                "subtotal": subtotal,
                "tax_amount": tax_amount,
                "tax_rate": tax_rate,
                "stated_total": grand_total,
                "matches": True,
                "message": (
                    f"Invoice fully reconciled: Items Subtotal (₹{subtotal:,.2f})"
                    f"{tax_label} (₹{tax_amount:,.2f}) matches Grand Total (₹{grand_total:,.2f})."
                )
            }
        elif not items_match_subtotal:
            discrepancy = round(items_total - subtotal, 2)
            return {
                "calculated_total": round(items_total + tax_amount, 2),
                "items_total": items_total,
                "subtotal": subtotal,
                "tax_amount": tax_amount,
                "tax_rate": tax_rate,
                "stated_total": grand_total,
                "matches": False,
                "message": (
                    f"Subtotal mismatch: Sum of repair items is ₹{items_total:,.2f}, "
                    f"but stated subtotal is ₹{subtotal:,.2f} (variance: ₹{discrepancy:,.2f})."
                )
            }
        else:
            discrepancy = round(calculated_grand - grand_total, 2)
            return {
                "calculated_total": calculated_grand,
                "items_total": items_total,
                "subtotal": subtotal,
                "tax_amount": tax_amount,
                "tax_rate": tax_rate,
                "stated_total": grand_total,
                "matches": False,
                "message": (
                    f"Tax calculation discrepancy: Subtotal + Tax = ₹{calculated_grand:,.2f}, "
                    f"but stated grand total is ₹{grand_total:,.2f} (variance: ₹{discrepancy:,.2f})."
                )
            }

    # Case 2: Direct reconciliation without explicit subtotal
    matches = abs(items_total - grand_total) < 0.05

    return {
        "calculated_total": items_total,
        "items_total": items_total,
        "subtotal": items_total,
        "tax_amount": tax_amount,
        "tax_rate": tax_rate,
        "stated_total": grand_total,
        "matches": matches,
        "message": (
            f"Invoice total matches: ₹{items_total:,.2f}."
            if matches
            else f"Invoice total mismatch: Calculated ₹{items_total:,.2f} vs Stated ₹{grand_total:,.2f}."
        )
    }


def build_invoice_record(pdf_path):
    """Run the complete invoice extraction pipeline."""

    result = process_invoice(pdf_path)

    text = result["cleaned_text"]

    details = extract_invoice_details(text)
    items = extract_repair_items(text)
    financial_totals = extract_financial_totals(text)
    stated_total = financial_totals.get("grand_total") or extract_invoice_total(text)

    validation = validate_invoice_total(
        items,
        stated_total,
        totals=financial_totals
    )

    return {
        "file_name": result["file_name"],
        "extraction_method": result["extraction_method"],
        "invoice_details": details,
        "repair_items": items,
        "total_validation": validation,
        "financial_totals": financial_totals,
        "raw_text": result["raw_text"]
    }
