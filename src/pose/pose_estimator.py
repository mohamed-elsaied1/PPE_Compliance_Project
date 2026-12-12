from ultralytics import YOLO

from src.config import (
    POSE_MODEL_PATH,
    DEVICE,
    POSE_CONFIDENCE,
    IMAGE_SIZE
)


class PoseEstimator:

    def __init__(self):
        if not POSE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pose model not found: {POSE_MODEL_PATH}"
            )

        self.model = YOLO(str(POSE_MODEL_PATH))

    def estimate(self, image):

        results = self.model.predict(
            source=image,
            conf=POSE_CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )

        workers = []

        for result in results:

            if result.keypoints is None or result.boxes is None:
                continue

            keypoints_data = result.keypoints.data

            for i, box in enumerate(result.boxes):

                x1, y1, x2, y2 = map(
                    float, box.xyxy[0].tolist()
                )

                keypoints = keypoints_data[i].tolist()

                workers.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(box.conf[0].item()),
                    "keypoints": [
                        {
                            "x": float(point[0]),
                            "y": float(point[1]),
                            "confidence": float(point[2])
                        }
                        for point in keypoints
                    ]
                })

        return workers
