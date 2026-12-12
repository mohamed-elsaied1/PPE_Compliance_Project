from collections import defaultdict

from src.config import PPE_CLASSES, MIN_EVIDENCE, DECISION_THRESHOLD


class ComplianceEvaluator:

    def evaluate_image(self, workers, matching_result):
        records = matching_result["matched_records"]
        report = []

        for worker in workers:
            worker_id = worker["worker_id"]
            worker_records = [
                r for r in records if r["worker_id"] == worker_id
            ]

            ppe_status = {}

            for ppe_type in PPE_CLASSES:
                statuses = [
                    r["status"] for r in worker_records
                    if r["ppe_type"] == ppe_type
                ]

                if "DETECTED" in statuses and "MISSING INDICATION" in statuses:
                    status = "CONFLICT"
                elif "DETECTED" in statuses:
                    status = "DETECTED"
                elif "MISSING INDICATION" in statuses:
                    status = "MISSING INDICATION"
                else:
                    status = "NOT DETECTED"

                ppe_status[ppe_type] = status

            detected = sum(v == "DETECTED" for v in ppe_status.values())
            missing = sum(v == "MISSING INDICATION" for v in ppe_status.values())
            conflicts = sum(v == "CONFLICT" for v in ppe_status.values())
            unknown = sum(v == "NOT DETECTED" for v in ppe_status.values())

            known = detected + missing
            percentage = (detected / known * 100) if known else None

            if conflicts:
                overall = "REQUIRES REVIEW"
            elif known == 0:
                overall = "INSUFFICIENT EVIDENCE"
            elif missing:
                overall = "NON-COMPLIANT INDICATION"
            elif unknown:
                overall = "INSUFFICIENT EVIDENCE"
            else:
                overall = "COMPLIANT INDICATION"

            report.append({
                "worker_id": worker_id,
                "ppe_status": ppe_status,
                "detected": detected,
                "missing": missing,
                "conflicts": conflicts,
                "not_detected": unknown,
                "compliance_percentage": percentage,
                "overall_status": overall
            })

        return report

    def evaluate_temporal(self, evidence):
        report = []

        for worker_id, ppe_data in evidence.items():
            ppe_status = {}
            detected_count = 0
            missing_count = 0
            uncertain_count = 0

            for ppe_type in PPE_CLASSES:
                observations = ppe_data.get(ppe_type, [])
                total = len(observations)

                if total < MIN_EVIDENCE:
                    status = "UNCERTAIN"
                else:
                    positive = sum(observations)
                    ratio = positive / total

                    if ratio >= DECISION_THRESHOLD:
                        status = "DETECTED"
                    elif ratio <= (1 - DECISION_THRESHOLD):
                        status = "MISSING"
                    else:
                        status = "UNCERTAIN"

                ppe_status[ppe_type] = status

                if status == "DETECTED":
                    detected_count += 1
                elif status == "MISSING":
                    missing_count += 1
                else:
                    uncertain_count += 1

            known = detected_count + missing_count
            percentage = (
                detected_count / known * 100 if known else None
            )

            if known == 0:
                overall = "INSUFFICIENT EVIDENCE"
            elif missing_count:
                overall = "NON-COMPLIANT"
            elif uncertain_count:
                overall = "INSUFFICIENT EVIDENCE"
            else:
                overall = "COMPLIANT"

            report.append({
                "worker_id": worker_id,
                "ppe_status": ppe_status,
                "detected": detected_count,
                "missing": missing_count,
                "uncertain": uncertain_count,
                "compliance_percentage": percentage,
                "overall_status": overall
            })

        return report
