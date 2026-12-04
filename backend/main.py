
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache
from io import BytesIO
from threading import Lock
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)
from fastapi.openapi.utils import get_openapi
from fastapi.encoders import jsonable_encoder
from PIL import Image, UnidentifiedImageError

from utils.damage_detection import (
    load_damage_model,
    detect_vehicle_damage
)
from utils.invoice_processing import build_invoice_record
from utils.claim_audit import generate_audit_report


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "cardd_yolov8n_seg_final.pt"
)

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}

analysis_lock = Lock()


app = FastAPI(
    title="ClaimGuard AI API",
    description="Vehicle Damage Forensic and Insurance Claim Audit Engine",
    version="1.0.0"
)

app.openapi_version = "3.0.3"


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_damage_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Damage model not found: {MODEL_PATH}"
        )

    return load_damage_model(
        str(MODEL_PATH),
        device="cpu"
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "service": "ClaimGuard AI API"
    }


# --------------------------------------------------
# UPLOAD VALIDATION
# --------------------------------------------------

@app.post("/upload-claim")
async def upload_claim(

    images: Annotated[
        list[UploadFile],
        File(
            description="Upload one or more vehicle damage photographs"
        )
    ],

    invoice: Annotated[
        UploadFile,
        File(
            description="Upload the vehicle repair invoice PDF"
        )
    ]
):

    if not images:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one damage image"
        )

    for img in images:

        if img.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format: {img.filename}"
            )

    if (
        not invoice.filename
        or not invoice.filename.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Repair invoice must be a PDF"
        )

    return {
        "status": "received",
        "image_count": len(images),
        "images": [img.filename for img in images],
        "invoice": invoice.filename,
        "message": "Claim files received successfully"
    }


# --------------------------------------------------
# MAIN CLAIM ANALYSIS API
# --------------------------------------------------

@app.post("/analyze-claim")
def analyze_claim(

    images: Annotated[
        list[UploadFile],
        File(
            description="Upload one or more vehicle damage photographs"
        )
    ],

    invoice: Annotated[
        UploadFile,
        File(
            description="Upload the vehicle repair invoice PDF"
        )
    ],

    confidence: float = Form(
        0.25,
        description="YOLO confidence threshold between 0.10 and 0.90"
    )

):

    # Validate confidence

    if not 0.10 <= confidence <= 0.90:

        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.10 and 0.90"
        )

    # Validate images

    if not images:

        raise HTTPException(
            status_code=400,
            detail="Upload at least one damage image"
        )

    for img in images:

        if img.content_type not in ALLOWED_IMAGE_TYPES:

            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format: {img.filename}"
            )

    # Validate invoice

    if (
        not invoice.filename
        or not invoice.filename.lower().endswith(".pdf")
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF invoice"
        )

    original_invoice_filename = invoice.filename

    invoice_bytes = invoice.file.read()

    if not invoice_bytes:

        raise HTTPException(
            status_code=400,
            detail="The invoice PDF is empty"
        )

    # Read uploaded images

    image_data = []

    for img in images:

        data = img.file.read()

        if not data:

            raise HTTPException(
                status_code=400,
                detail=f"Empty image: {img.filename}"
            )

        image_data.append(
            (img.filename, data)
        )

    try:

        with TemporaryDirectory() as temp_dir:

            # Save invoice temporarily

            invoice_path = (
                Path(temp_dir) / "invoice.pdf"
            )

            invoice_path.write_bytes(invoice_bytes)

            # Process invoice

            invoice_record = build_invoice_record(
                invoice_path
            )

            image_results = []
            all_detected_damages = set()

            # Load model and process images

            with analysis_lock:

                model = get_damage_model()

                for filename, data in image_data:

                    try:

                        with Image.open(
                            BytesIO(data)
                        ) as source:

                            image = source.convert("RGB")

                    except (
                        UnidentifiedImageError,
                        OSError
                    ):

                        raise HTTPException(
                            status_code=400,
                            detail=f"Invalid image file: {filename}"
                        )

                    # Run YOLO segmentation

                    result = detect_vehicle_damage(
                        model,
                        image,
                        confidence=confidence
                    )

                    all_detected_damages.update(
                        result["detected_damages"]
                    )

                    # Convert annotated image to Base64

                    annotated_buffer = BytesIO()

                    result["annotated_image"].save(
                        annotated_buffer,
                        format="PNG"
                    )

                    annotated_base64 = base64.b64encode(
                        annotated_buffer.getvalue()
                    ).decode("utf-8")

                    # Store image analysis

                    image_results.append({

                        "file_name": filename,

                        "image_width": result["image_width"],

                        "image_height": result["image_height"],

                        "total_image_pixels": result["total_image_pixels"],

                        "detections": result["detections"],

                        "detected_damages": result["detected_damages"],

                        "combined_damage_pixels": result[
                            "combined_damage_pixels"
                        ],

                        "combined_damage_percentage": result[
                            "combined_damage_percentage"
                        ],

                        "annotated_image_base64": annotated_base64,

                        "annotated_image_mime_type": "image/png"

                    })

            # Prepare combined damage information

            damage_result = {

                "detected_damages": sorted(
                    all_detected_damages
                )

            }

            # Generate audit report

            audit_report = generate_audit_report(
                invoice_record,
                damage_result
            )

            # Return complete API response

            response_data = {

                "status": "success",

                "message": "Claim analysis completed",

                "confidence": confidence,

                "image_count": len(image_results),

                "image_analysis": image_results,

                "invoice_analysis": {

                    "file_name": original_invoice_filename,

                    "extraction_method": invoice_record[
                        "extraction_method"
                    ],

                    "invoice_details": invoice_record[
                        "invoice_details"
                    ],

                    "repair_items": invoice_record[
                        "repair_items"
                    ],

                    "financial_totals": invoice_record[
                        "financial_totals"
                    ],

                    "total_validation": invoice_record[
                        "total_validation"
                    ]

                },

                "audit_report": audit_report

            }

            return jsonable_encoder(response_data)

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Claim analysis failed: "
                f"{type(exc).__name__}: {str(exc)}"
            )
        ) from exc


# --------------------------------------------------
# CUSTOM OPENAPI CONFIGURATION
# --------------------------------------------------

def custom_openapi():

    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
        openapi_version="3.0.3"
    )

    def fix_file_schema(node):

        if isinstance(node, dict):

            if (
                node.get("contentMediaType")
                == "application/octet-stream"
            ):

                node.pop("contentMediaType")
                node["format"] = "binary"

            for value in node.values():
                fix_file_schema(value)

        elif isinstance(node, list):

            for item in node:
                fix_file_schema(item)

    fix_file_schema(schema)

    app.openapi_schema = schema

    return app.openapi_schema


app.openapi = custom_openapi