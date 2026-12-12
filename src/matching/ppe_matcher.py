from src.config import PPE_CLASSES


class PPEMatcher:

    def __init__(self, min_ioa=0.5):
        self.min_ioa = min_ioa

    @staticmethod
    def calculate_ioa(worker_box, equipment_box):
        wx1, wy1, wx2, wy2 = worker_box
        ex1, ey1, ex2, ey2 = equipment_box

        ix1 = max(wx1, ex1)
        iy1 = max(wy1, ey1)
        ix2 = min(wx2, ex2)
        iy2 = min(wy2, ey2)

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        equipment_area = max(0, ex2 - ex1) * max(0, ey2 - ey1)

        if equipment_area == 0:
            return 0.0

        return intersection / equipment_area

    def match(self, workers, detections):
        equipment = [
            d for d in detections
            if any(d["class_id"] in ids for ids in PPE_CLASSES.values())
        ]

        matched_records = []
        unmatched = []

        for item in equipment:
            ex1, ey1, ex2, ey2 = item["bbox"]
            center_x = (ex1 + ex2) / 2
            center_y = (ey1 + ey2) / 2

            candidates = []

            for worker in workers:
                wx1, wy1, wx2, wy2 = worker["bbox"]

                center_inside = (
                    wx1 <= center_x <= wx2
                    and wy1 <= center_y <= wy2
                )

                if not center_inside:
                    continue

                ioa = self.calculate_ioa(worker["bbox"], item["bbox"])

                if ioa >= self.min_ioa:
                    candidates.append((ioa, worker))

            if not candidates:
                unmatched.append(item)
                continue

            best_ioa, best_worker = max(
                candidates, key=lambda x: x[0]
            )

            ppe_type = next(
                name for name, ids in PPE_CLASSES.items()
                if item["class_id"] in ids
            )

            positive_id, negative_id = PPE_CLASSES[ppe_type]

            status = (
                "DETECTED"
                if item["class_id"] == positive_id
                else "MISSING INDICATION"
            )

            matched_records.append({
                "worker_id": best_worker["worker_id"],
                "ppe_type": ppe_type,
                "status": status,
                "class_name": item["class_name"],
                "confidence": item["confidence"],
                "ioa": best_ioa,
                "bbox": item["bbox"]
            })

        return {
            "matched_records": matched_records,
            "unmatched": unmatched
        }
