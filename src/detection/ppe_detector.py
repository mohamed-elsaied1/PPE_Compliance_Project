from ultralytics import YOLO

from src.config import (
    PPE_MODEL_PATH,
    DEVICE,
    PPE_CONFIDENCE,
    IMAGE_SIZE,
    CLASS_NAMES
)


class PPEDetector:

    def __init__(self):
        if not PPE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"PPE model not found: {PPE_MODEL_PATH}"
            )

        self.model = YOLO(str(PPE_MODEL_PATH))

    def detect(self, image):
        results = self.model.predict(
            source=image,
            conf=PPE_CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = map(
                    float,
                    box.xyxy[0].tolist()
                )

                detections.append({
                    "class_id": class_id,
                    "class_name": CLASS_NAMES.get(
                        class_id, "unknown"
                    ),
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2]
                })

        return detections
