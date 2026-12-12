import argparse
import json

from src.pipeline import PPEPipeline


def main():
    parser = argparse.ArgumentParser(
        description="PPE Compliance Monitoring System"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image or video"
    )

    args = parser.parse_args()

    print("=" * 55)
    print("PPE COMPLIANCE MONITORING SYSTEM")
    print("=" * 55)

    pipeline = PPEPipeline()
    result = pipeline.run(args.source)

    print(json.dumps(result, indent=4, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
