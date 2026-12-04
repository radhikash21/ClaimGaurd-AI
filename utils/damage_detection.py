from ultralytics import YOLO
import numpy as np
from PIL import Image

CLASS_NAMES = {
    0: "dent",
    1: "scratch",
    2: "crack",
    3: "glass shatter",
    4: "lamp broken",
    5: "tire flat"
}


def load_damage_model(model_path, device=None):
    """Load the trained YOLOv8 segmentation model."""
    model = YOLO(model_path)

    if device is not None:
        model.to(device)

    return model


def detect_vehicle_damage(model, image, confidence=0.25):
    """
    Detect and segment vehicle damage.

    Parameters:
        model: Loaded YOLO segmentation model.
        image: PIL image or image path.
        confidence: Minimum detection confidence.

    Returns:
        Dictionary containing detections, image-level summary, and annotated segmentation image.
    """

    if isinstance(image, Image.Image):
        image_np = np.array(image.convert("RGB"))
    else:
        image_np = image

    results = model.predict(
        source=image_np,
        conf=confidence,
        imgsz=640,
        retina_masks=True,
        verbose=False
    )

    result = results[0]

    height, width = result.orig_shape
    total_pixels = height * width

    detections = []
    combined_mask = np.zeros(
        (height, width),
        dtype=bool
    )

    if result.masks is not None and result.boxes is not None:

        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes

        for index, mask in enumerate(masks):

            damage_class = int(
                boxes.cls[index].item()
            )

            confidence_score = float(
                boxes.conf[index].item()
            )

            damage_name = CLASS_NAMES.get(
                damage_class,
                "unknown"
            )

            binary_mask = mask > 0.5

            damage_pixels = int(
                np.sum(binary_mask)
            )

            damage_percentage = (
                damage_pixels / total_pixels
            ) * 100

            combined_mask |= binary_mask

            detections.append({
                "damage_class": damage_name,
                "confidence": round(
                    confidence_score, 4
                ),
                "damage_pixels": damage_pixels,
                "image_area_percentage": round(
                    damage_percentage, 4
                )
            })

    combined_damage_pixels = int(
        np.sum(combined_mask)
    )

    combined_damage_percentage = (
        combined_damage_pixels / total_pixels
    ) * 100

    detected_classes = sorted({
        item["damage_class"]
        for item in detections
    })

    # Generate annotated image overlay from YOLO result.plot()
    annotated_array = result.plot()
    # Ultralytics result.plot() outputs BGR numpy array; convert to RGB for PIL Image
    annotated_image = Image.fromarray(annotated_array[..., ::-1])

    return {
        "image_width": width,
        "image_height": height,
        "total_image_pixels": total_pixels,
        "detections": detections,
        "detected_damages": detected_classes,
        "combined_damage_pixels": combined_damage_pixels,
        "combined_damage_percentage": round(
            combined_damage_percentage, 4
        ),
        "annotated_image": annotated_image,
        "annotated_array": annotated_array
    }
