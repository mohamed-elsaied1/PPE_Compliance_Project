import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.config import (
    PPE_MODEL_PATH,
    DEVICE,
    PPE_CONFIDENCE,
    IMAGE_SIZE,
    TRACKER,
    PPE_CLASSES,
    OUTPUT_VIDEOS_DIR,
    OUTPUT_REPORTS_DIR
)

from src.matching.ppe_matcher import PPEMatcher
from src.compliance.compliance_evaluator import ComplianceEvaluator


class VideoProcessor:

    def __init__(self, model=None):

        if model is None:
            if not PPE_MODEL_PATH.exists():
                raise FileNotFoundError(PPE_MODEL_PATH)

            self.model = YOLO(str(PPE_MODEL_PATH))
        else:
            self.model = model

        self.matcher = PPEMatcher()
        self.evaluator = ComplianceEvaluator()

    def process(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_dir = OUTPUT_VIDEOS_DIR / video_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        avi_path = output_dir / "annotated_video.avi"
        mp4_path = output_dir / "annotated_video.mp4"

        writer = cv2.VideoWriter(
            str(avi_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Cannot create output video.")

        # Each worker -> each PPE type -> list of observations.
        # 1 = positive PPE detection.
        # 0 = explicit negative PPE detection.
        evidence = defaultdict(
            lambda: defaultdict(list)
        )

        frame_count = 0

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_count += 1

                results = self.model.track(
                    source=frame,
                    conf=PPE_CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    device=DEVICE,
                    tracker=TRACKER,
                    persist=True,
                    verbose=False
                )

                result = results[0]

                detections = []
                workers = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())

                        bbox = list(
                            map(float, box.xyxy[0].tolist())
                        )

                        detection = {
                            "class_id": class_id,
                            "class_name": self.model.names[class_id],
                            "confidence": confidence,
                            "bbox": bbox
                        }

                        detections.append(detection)

                        x1, y1, x2, y2 = map(int, bbox)

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 200, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"{detection['class_name']} {confidence:.2f}",
                            (x1, max(20, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 200, 0),
                            1
                        )

                        # Person tracking
                        if class_id == 5:

                            track_id = (
                                int(box.id[0].item())
                                if box.id is not None
                                else None
                            )

                            if track_id is not None:

                                workers.append({
                                    **detection,
                                    "worker_id": track_id
                                })

                # Initialize every visible tracked worker.
                for worker in workers:
                    _ = evidence[worker["worker_id"]]

                matching = self.matcher.match(
                    workers,
                    detections
                )

                # Group PPE detections by worker and PPE type.
                frame_observations = defaultdict(
                    lambda: defaultdict(list)
                )

                for record in matching["matched_records"]:

                    worker_id = record["worker_id"]
                    ppe_type = record["ppe_type"]

                    frame_observations[worker_id][ppe_type].append(
                        record
                    )

                # One observation maximum per worker/PPE/frame.
                for worker_id, ppe_data in frame_observations.items():

                    for ppe_type, records in ppe_data.items():

                        statuses = {
                            record["status"]
                            for record in records
                        }

                        # Conflicting positive and negative detections:
                        # skip this frame for this PPE type.
                        if len(statuses) > 1:
                            continue

                        # Select the strongest detection.
                        best_record = max(
                            records,
                            key=lambda record: record["confidence"]
                        )

                        observation = (
                            1
                            if best_record["status"] == "DETECTED"
                            else 0
                        )

                        evidence[worker_id][ppe_type].append(
                            observation
                        )

                # Draw worker IDs.
                for worker in workers:

                    x1, y1, x2, y2 = map(
                        int,
                        worker["bbox"]
                    )

                    cv2.putText(
                        frame,
                        f"Worker ID: {worker['worker_id']}",
                        (x1, min(height - 5, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                writer.write(frame)

        finally:
            cap.release()
            writer.release()

        # Temporal compliance evaluation.
        report = self.evaluator.evaluate_temporal(
            evidence
        )

        report_path = OUTPUT_REPORTS_DIR / (
            f"temporal_ppe_report_{video_path.stem}.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Convert AVI to H.264 MP4.
        try:

            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i", str(avi_path),
                    "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(mp4_path)
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

        except Exception:

            mp4_path = avi_path

        return {
            "video": str(mp4_path),
            "report": str(report_path),
            "frames_processed": frame_count,
            "workers": len(evidence),
            "results": report
        }
