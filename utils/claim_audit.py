import re

# Damage words that name a YOLO category. Part names are intentionally absent.
# The model detects damage categories only. A detected dent does not locate a
# bumper, fender, door, lamp, or any other component.
DAMAGE_TERM_MAPPING = {
    "glass shatter": ["glass shatter"],
    "broken glass": ["glass shatter"],
    "lamp broken": ["lamp broken"],
    "broken lamp": ["lamp broken"],
    "flat tire": ["tire flat"],
    "flat tyre": ["tire flat"],
    "puncture": ["tire flat"],
    "dent": ["dent"],
    "dents": ["dent"],
    "dented": ["dent"],
    "denting": ["dent"],
    "scratch": ["scratch"],
    "scratches": ["scratch"],
    "scratched": ["scratch"],
    "crack": ["crack"],
    "cracks": ["crack"],
    "cracked": ["crack"],
    "shatter": ["glass shatter"],
    "shattered": ["glass shatter"],
}

# Body-part words used only to choose a neutral finding. They never verify damage.
BODY_PART_TERMS = (
    "quarter panel",
    "body panel",
    "door panel",
    "rocker panel",
    "running board",
    "side mirror",
    "tail light",
    "tail lamp",
    "fog light",
    "fog lamp",
    "headlight",
    "headlamp",
    "taillight",
    "windshield",
    "windscreen",
    "rearview",
    "tailgate",
    "bumper",
    "fender",
    "bonnet",
    "hood",
    "boot",
    "trunk",
    "roof",
    "mirror",
    "grille",
    "gril",
    "window",
    "pillar",
    "door",
    "panel",
    "glass",
    "tire",
    "tyre",
    "wheel",
    "rim",
    "lamp",
    "light",
    "indicator",
)

# Interior and electrical "panel" lines are not body panels.
NON_BODY_PANEL_TERMS = {
    "instrument", "fuse", "control", "electrical", "meter",
    "switch", "audio", "navigation", "solar", "dash", "cluster"
}

# Component terms that provide related part-repair evidence for component-specific
# YOLO categories when the line does not explicitly name a damage category.
# Related part evidence never verifies damage or proves part location.
PART_DAMAGE_EVIDENCE_MAPPING = {
    "headlight": ["lamp broken"],
    "headlights": ["lamp broken"],
    "headlamp": ["lamp broken"],
    "headlamps": ["lamp broken"],
    "tail light": ["lamp broken"],
    "tail lights": ["lamp broken"],
    "taillight": ["lamp broken"],
    "taillights": ["lamp broken"],
    "tail lamp": ["lamp broken"],
    "tail lamps": ["lamp broken"],
    "taillamp": ["lamp broken"],
    "taillamps": ["lamp broken"],
    "fog light": ["lamp broken"],
    "fog lights": ["lamp broken"],
    "fog lamp": ["lamp broken"],
    "fog lamps": ["lamp broken"],
    "brake light": ["lamp broken"],
    "brake lights": ["lamp broken"],
    "reverse light": ["lamp broken"],
    "parking light": ["lamp broken"],
    "corner light": ["lamp broken"],
    "signal light": ["lamp broken"],
    "indicator": ["lamp broken"],
    "indicators": ["lamp broken"],
    "turn signal": ["lamp broken"],
    "lamp": ["lamp broken"],
    "lamps": ["lamp broken"],
    "light": ["lamp broken"],
    "windshield glass": ["glass shatter"],
    "windscreen glass": ["glass shatter"],
    "front glass": ["glass shatter"],
    "rear glass": ["glass shatter"],
    "back glass": ["glass shatter"],
    "backglass": ["glass shatter"],
    "door glass": ["glass shatter"],
    "quarter glass": ["glass shatter"],
    "vent glass": ["glass shatter"],
    "sunroof glass": ["glass shatter"],
    "moonroof glass": ["glass shatter"],
    "windshield": ["glass shatter"],
    "windscreen": ["glass shatter"],
    "window": ["glass shatter"],
    "windows": ["glass shatter"],
    "glass": ["glass shatter"],
    "tire": ["tire flat"],
    "tires": ["tire flat"],
    "tyre": ["tire flat"],
    "tyres": ["tire flat"],
    "wheel": ["tire flat"],
}

NON_EXTERIOR_LIGHT_TERMS = {
    "check", "engine", "warning", "dashboard", "cabin", "interior",
    "dome", "reading", "courtesy", "cluster",
}
NON_GLASS_WINDOW_TERMS = {"switch", "motor", "regulator", "tint", "film"}
NON_GLASS_WINDSHIELD_TERMS = {"wiper", "wipers", "washer", "fluid", "blade", "blades"}
NON_TIRE_WHEEL_TERMS = {"steering", "alignment", "balancing", "bearing", "cover", "cap"}

STATUS_CATEGORY_CONSISTENT = "Category-consistent — location unverified"
STATUS_PART_NEUTRAL = "Part named — damage category not stated"
STATUS_MANUAL_REVIEW = "Needs manual verification"
STATUS_SERVICE = "Service charge - separate review"

NOT_MENTIONED_LABEL = "Not mentioned in invoice"
REVIEW_PRIORITY_INDEX_NAME = "Claim Review Priority Index"

MISMATCH_POINTS = 30
UNVERIFIED_TOTAL_POINTS = 15
MANUAL_REVIEW_POINTS_EACH = 10
MANUAL_REVIEW_POINTS_CAP = 20


def _terms_in_text(text, terms):
    """Return terms present as whole words or phrases, longest first."""
    found = []
    for term in sorted(terms, key=len, reverse=True):
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, text):
            found.append(term)
    return found


def _named_damage_categories(description_lower):
    categories = []
    for term in _terms_in_text(description_lower, DAMAGE_TERM_MAPPING):
        categories.extend(DAMAGE_TERM_MAPPING[term])
    return sorted(set(categories))


def _names_body_part(description_lower):
    """True when the line names a body part. This does not confirm damage."""
    suppressed = set()
    if any(term in description_lower for term in NON_BODY_PANEL_TERMS):
        suppressed.add("panel")

    for part in _terms_in_text(description_lower, BODY_PART_TERMS):
        if part not in suppressed:
            return True
    return False


def _related_part_categories(description_lower, excluded_categories=None):
    """
    Return damage categories related to component terms on a repair line.

    Excludes categories already explicitly named on the line. Related part
    evidence does not prove damage occurred or verify part location.
    """
    excluded = {cat.lower() for cat in (excluded_categories or ())}
    suppressed_terms = set()

    desc_words = set(re.findall(r"\b[a-z]+\b", description_lower))
    if desc_words.intersection(NON_EXTERIOR_LIGHT_TERMS):
        suppressed_terms.add("light")
    if desc_words.intersection(NON_GLASS_WINDOW_TERMS):
        suppressed_terms.update({"window", "windows"})
    if desc_words.intersection(NON_GLASS_WINDSHIELD_TERMS):
        suppressed_terms.update({"windshield", "windscreen"})
    if desc_words.intersection(NON_TIRE_WHEEL_TERMS):
        suppressed_terms.add("wheel")

    categories = []
    for term in _terms_in_text(description_lower, PART_DAMAGE_EVIDENCE_MAPPING):
        if term in suppressed_terms:
            continue
        for cat in PART_DAMAGE_EVIDENCE_MAPPING[term]:
            if cat not in excluded:
                categories.append(cat)
    return sorted(set(categories))


def _is_service_charge(description_lower):
    return (
        "labour" in description_lower
        or "labor" in description_lower
        or "service charge" in description_lower
        or "fitting charge" in description_lower
        or "inspection charge" in description_lower
    )


def compare_repairs_with_damage(repair_items, detected_damages):
    """
    Compare invoice lines with detected damage categories.

    A match means the same category is named on the line and detected in a
    photograph. It does not mean that category was found on the named part.
    """

    detected = {damage.lower() for damage in detected_damages}
    comparison = []

    for item in repair_items:
        description = item["description"]
        description_lower = description.lower()
        named_categories = _named_damage_categories(description_lower)

        if _is_service_charge(description_lower):
            status = STATUS_SERVICE
            matched_damages = []
            finding_type = "service_charge"
            related_part_damages = sorted(
                set(_related_part_categories(description_lower)).intersection(detected)
            )
        else:
            matched_damages = sorted(set(named_categories).intersection(detected))
            related_part_damages = sorted(
                set(
                    _related_part_categories(
                        description_lower,
                        excluded_categories=named_categories,
                    )
                ).intersection(detected)
            )

            if matched_damages:
                status = STATUS_CATEGORY_CONSISTENT
                finding_type = "category_consistent"
            elif named_categories:
                status = STATUS_MANUAL_REVIEW
                finding_type = "manual_review"
            elif _names_body_part(description_lower):
                status = STATUS_PART_NEUTRAL
                matched_damages = []
                finding_type = "part_named_neutral"
            else:
                status = STATUS_MANUAL_REVIEW
                matched_damages = []
                finding_type = "manual_review"

        comparison.append({
            "repair_description": description,
            "repair_amount": item["amount"],
            "status": status,
            "related_detected_damages": matched_damages,
            "related_part_damages": related_part_damages,
            "finding_type": finding_type,
        })

    return comparison


def summarize_damage_repair_coverage(detected_damages, repair_comparison):
    """
    Dynamically summarize detected damage categories against all extracted repair
    descriptions, separating explicit damage-category matches from related
    part-repair evidence and categories with no related repair found.
    """
    detected_set = {damage.lower() for damage in detected_damages}

    explicit_to_repairs = {}
    related_part_to_repairs = {}

    for item in repair_comparison:
        desc = item.get("repair_description", "")
        desc_lower = desc.lower()

        explicit_cats = {
            cat.lower() for cat in item.get("related_detected_damages", [])
        }.intersection(detected_set)
        for cat in explicit_cats:
            explicit_to_repairs.setdefault(cat, [])
            if desc and desc not in explicit_to_repairs[cat]:
                explicit_to_repairs[cat].append(desc)

        item_related_part = {
            cat.lower() for cat in item.get("related_part_damages", [])
        }.intersection(detected_set)
        if desc_lower:
            item_related_part.update(
                set(
                    _related_part_categories(
                        desc_lower,
                        excluded_categories=_named_damage_categories(desc_lower),
                    )
                ).intersection(detected_set)
            )

        for cat in item_related_part:
            related_part_to_repairs.setdefault(cat, [])
            if desc and desc not in related_part_to_repairs[cat]:
                related_part_to_repairs[cat].append(desc)

    explicit_categories = sorted(explicit_to_repairs.keys())
    related_only_categories = sorted(
        set(related_part_to_repairs.keys()) - set(explicit_categories)
    )
    no_related_repair_found = sorted(
        detected_set - set(explicit_categories) - set(related_only_categories)
    )

    summary_parts = []
    if explicit_categories:
        summary_parts.append(
            f"Explicit category match: {', '.join(explicit_categories)}"
        )
    if related_only_categories:
        summary_parts.append(
            f"Related part-repair evidence (location unverified): {', '.join(related_only_categories)}"
        )
    if no_related_repair_found:
        summary_parts.append(
            f"No related repair found: {', '.join(no_related_repair_found)}"
        )

    return {
        "explicit_damage_matches": [
            {
                "damage_category": cat,
                "repair_descriptions": explicit_to_repairs[cat],
            }
            for cat in explicit_categories
        ],
        "related_part_repairs": [
            {
                "damage_category": cat,
                "repair_descriptions": related_part_to_repairs[cat],
                "note": (
                    "Related part repair found — damage category and "
                    "location not explicitly verified."
                ),
            }
            for cat in related_only_categories
        ],
        "no_related_repair_found": no_related_repair_found,
        "summary_text": "; ".join(summary_parts) if summary_parts else "No damage categories detected.",
    }


def find_unbilled_damages(detected_damages, repair_comparison):
    """
    Detected categories with neither an explicit category match nor a related
    part-repair description in the invoice.

    The result means "Not mentioned in invoice". It is not evidence that a
    physical part was left unbilled.
    """
    summary = summarize_damage_repair_coverage(
        detected_damages,
        repair_comparison,
    )
    return summary["no_related_repair_found"]


def classify_total_verification(total_validation):
    """Return matched, mismatch, or unverified. A missing total is unverified."""
    if total_validation.get("stated_total") is None:
        return "unverified"
    if total_validation.get("matches", False):
        return "matched"
    return "mismatch"


def calculate_claim_risk(
    total_validation,
    repair_comparison,
    unbilled_damages,
    related_part_repairs=None,
):
    """
    Calculate the Claim Review Priority Index.

    The index is a rule-based review indicator. It is not a fraud probability.
    """

    score = 0
    reasons = []
    breakdown = []
    verification = classify_total_verification(total_validation)

    if verification == "mismatch":
        score += MISMATCH_POINTS
        reasons.append(
            "Stated invoice total does not match the calculated total "
            f"(+{MISMATCH_POINTS}). This is a numerical mismatch."
        )
        breakdown.append({
            "factor": "total_mismatch",
            "points": MISMATCH_POINTS,
        })
    elif verification == "unverified":
        score += UNVERIFIED_TOTAL_POINTS
        reasons.append(
            "Stated invoice total could not be read, so the total is unverified "
            f"(+{UNVERIFIED_TOTAL_POINTS}). This is not a numerical mismatch."
        )
        breakdown.append({
            "factor": "total_unverified",
            "points": UNVERIFIED_TOTAL_POINTS,
        })

    manual_reviews = [
        item for item in repair_comparison
        if item["status"] == STATUS_MANUAL_REVIEW
    ]
    if manual_reviews:
        review_points = min(
            len(manual_reviews) * MANUAL_REVIEW_POINTS_EACH,
            MANUAL_REVIEW_POINTS_CAP,
        )
        score += review_points
        reasons.append(
            f"{len(manual_reviews)} repair item(s) require manual verification "
            f"(+{review_points})."
        )
        breakdown.append({
            "factor": "manual_review",
            "points": review_points,
        })

    if related_part_repairs is None:
        explicit_cats = {
            cat.lower()
            for item in repair_comparison
            for cat in item.get("related_detected_damages", [])
        }
        unbilled_set = {cat.lower() for cat in unbilled_damages}
        related_part_categories = sorted(
            {
                cat.lower()
                for item in repair_comparison
                for cat in item.get("related_part_damages", [])
            }
            - explicit_cats
            - unbilled_set
        )
    else:
        related_part_categories = sorted(
            {
                (
                    entry["damage_category"].lower()
                    if isinstance(entry, dict)
                    else str(entry).lower()
                )
                for entry in related_part_repairs
            }
        )

    if related_part_categories:
        cat_list = ", ".join(related_part_categories)
        reasons.append(
            f"{len(related_part_categories)} detected damage "
            f"{'category has' if len(related_part_categories) == 1 else 'categories have'} "
            f"related part-repair evidence ({cat_list}) without an explicit damage "
            f"category description (+0). Related evidence does not confirm damage or location."
        )
        breakdown.append({
            "factor": "related_part_repairs",
            "points": 0,
        })

    if unbilled_damages:
        cat_list = ", ".join(unbilled_damages)
        reasons.append(
            f"{len(unbilled_damages)} detected damage "
            f"{'category is' if len(unbilled_damages) == 1 else 'categories are'} "
            f"{NOT_MENTIONED_LABEL.lower()} ({cat_list}) (+0). Informational only."
        )
        breakdown.append({
            "factor": "categories_not_mentioned",
            "points": 0,
        })

    score = min(score, 100)

    if score >= 60:
        priority = "High"
    elif score >= 30:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "risk_score": score,
        "score_name": REVIEW_PRIORITY_INDEX_NAME,
        "priority": priority,
        "reasons": reasons,
        "score_breakdown": breakdown,
        "total_verification": verification,
        "interpretation": (
            "Rule-based claim review priority index. Not a fraud probability. "
            "Detected damage categories do not identify a vehicle part."
        ),
    }


def generate_audit_report(invoice_record, damage_result):
    """Combine invoice and damage results into one audit report."""

    repair_items = invoice_record["repair_items"]
    detected_damages = damage_result.get("detected_damages", [])
    total_validation = invoice_record["total_validation"]

    repair_comparison = compare_repairs_with_damage(
        repair_items,
        detected_damages
    )
    damage_summary = summarize_damage_repair_coverage(
        detected_damages,
        repair_comparison
    )
    not_mentioned = damage_summary["no_related_repair_found"]
    related_part_repairs = [
        entry["damage_category"]
        for entry in damage_summary["related_part_repairs"]
    ]
    risk_assessment = calculate_claim_risk(
        total_validation,
        repair_comparison,
        not_mentioned,
        related_part_repairs=damage_summary["related_part_repairs"],
    )

    verification = risk_assessment["total_verification"]
    if verification == "matched":
        total_matches = True
    elif verification == "mismatch":
        total_matches = False
    else:
        total_matches = None

    return {
        "invoice_details": invoice_record["invoice_details"],
        "invoice_total": total_validation["stated_total"],
        "calculated_total": total_validation["calculated_total"],
        "total_matches": total_matches,
        "total_verification": verification,
        "detected_damages": detected_damages,
        "repair_comparison": repair_comparison,
        "related_part_damages": related_part_repairs,
        "damage_audit_summary": damage_summary,
        "unbilled_damages": not_mentioned,
        "unbilled_damages_label": NOT_MENTIONED_LABEL,
        "risk_assessment": risk_assessment,
        "disclaimer": (
            "This is a preliminary automated audit. "
            "The Claim Review Priority Index is a rule-based review indicator, "
            "not a fraud probability. "
            "A detected damage category does not prove which part was damaged. "
            "Categories absent from invoice lines are not mentioned in the invoice. "
            "All flagged findings require human verification."
        ),
    }
