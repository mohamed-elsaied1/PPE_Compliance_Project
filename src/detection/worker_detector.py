from src.config import PERSON_CLASS_ID


class WorkerDetector:

    def detect(self, detections):
        workers = []

        for detection in detections:
            if detection["class_id"] == PERSON_CLASS_ID:
                workers.append(detection.copy())

        for index, worker in enumerate(workers, start=1):
            worker["worker_id"] = index

        return workers
