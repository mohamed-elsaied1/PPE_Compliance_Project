import json
from pathlib import Path

import cv2

from src.detection.ppe_detector import PPEDetector
from src.detection.worker_detector import WorkerDetector
from src.matching.ppe_matcher import PPEMatcher
from src.compliance.compliance_evaluator import ComplianceEvaluator
from src.video.video_processor import VideoProcessor

from src.config import (
    OUTPUT_IMAGES_DIR,
    OUTPUT_REPORTS_DIR
)


class PPEPipeline:

    def __init__(self):

        self.ppe_detector = PPEDetector()
        self.worker_detector = WorkerDetector()
        self.matcher = PPEMatcher()
        self.evaluator = ComplianceEvaluator()

        # Video processor is created only when needed.
        # It will reuse the already loaded PPE model.
        self.video_processor = None

    def process_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        detections = self.ppe_detector.detect(
            str(image_path)
        )

        workers = self.worker_detector.detect(
            detections
        )

        matching = self.matcher.match(
            workers,
            detections
        )

        report = self.evaluator.evaluate_image(
            workers,
            matching
        )

        annotated = image.copy()

        for detection in detections:

            x1, y1, x2, y2 = map(
                int,
                detection["bbox"]
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 200, 0),
                2
            )

            cv2.putText(
                annotated,
                detection["class_name"],
                (x1, max(20, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 0),
                1
            )

        for worker in workers:

            x1, y1, x2, y2 = map(
                int,
                worker["bbox"]
            )

            cv2.putText(
                annotated,
                f"Worker {worker['worker_id']}",
                (x1, max(20, y1 - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        image_output = (
            OUTPUT_IMAGES_DIR /
            f"{image_path.stem}_result.jpg"
        )

        cv2.imwrite(
            str(image_output),
            annotated
        )

        report_output = (
            OUTPUT_REPORTS_DIR /
            f"{image_path.stem}_image_report.json"
        )

        with open(
            report_output,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        return {
            "image": str(image_output),
            "report": str(report_output),
            "total_detections": len(detections),
            "total_workers": len(workers),
            "matching": matching,
            "results": report
        }

    def process_video(self, video_path):

        if self.video_processor is None:

            self.video_processor = VideoProcessor(
                model=self.ppe_detector.model
            )

        return self.video_processor.process(
            video_path
        )

    def run(self, source):

        source = Path(source)

        if not source.exists():
            raise FileNotFoundError(source)

        image_extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }

        video_extensions = {
            ".mp4", ".avi", ".mov", ".mkv"
        }

        if source.suffix.lower() in image_extensions:
            return self.process_image(source)

        if source.suffix.lower() in video_extensions:
            return self.process_video(source)

        raise ValueError(
            f"Unsupported file type: {source.suffix}"
        )
