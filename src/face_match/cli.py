"""Command-line interface for quick 1:1 verification and face detection."""

import argparse
import json
from pathlib import Path
import sys

from face_match.sdk import detect_faces, verify_faces


def main() -> None:
    """Entry point for the `face-match` CLI."""
    parser = argparse.ArgumentParser(
        prog="face-match",
        description="SCRFD + ArcFace (ONNX Runtime) face verification and detection CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Compare two face images (1:1 verification).")
    p_verify.add_argument("image_a", type=Path, help="Path to reference photo.")
    p_verify.add_argument("image_b", type=Path, help="Path to comparison photo.")
    p_verify.add_argument("--threshold", type=float, default=None, help="Cosine similarity threshold.")
    p_verify.add_argument(
        "--enforce-quality",
        action="store_true",
        help="Fail if either face fails the face quality gate.",
    )

    p_detect = sub.add_parser("detect", help="Detect faces and inspect face quality metrics.")
    p_detect.add_argument("image", type=Path, help="Path to input image.")

    args = parser.parse_args()
    try:
        if args.command == "verify":
            result = verify_faces(
                args.image_a,
                args.image_b,
                threshold=args.threshold,
                enforce_quality=args.enforce_quality,
            )
        else:
            result = {"faces": detect_faces(args.image)}
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
