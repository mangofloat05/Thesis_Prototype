from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture head/wing/leg images for a chick.")
    parser.add_argument("--chick-id", required=True, help="Identifier for the chick, e.g., CHICK001")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "data" / "captures"),
        help="Base folder for saved images",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / args.chick_id
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Unable to open camera. Try a different --camera index.")

    instructions = [
        "Press H to save head image",
        "Press W to save wing image",
        "Press L to save leg image",
        "Press Q to quit",
    ]

    print("\n".join(instructions))

    while True:
        success, frame = cap.read()
        if not success:
            continue

        overlay_y = 20
        for line in instructions:
            cv2.putText(frame, line, (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            overlay_y += 24

        cv2.imshow("Capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break
        if key in (ord("h"), ord("H")):
            cv2.imwrite(str(output_dir / f"{args.chick_id}_head.jpg"), frame)
            print("Saved head image")
        if key in (ord("w"), ord("W")):
            cv2.imwrite(str(output_dir / f"{args.chick_id}_wing.jpg"), frame)
            print("Saved wing image")
        if key in (ord("l"), ord("L")):
            cv2.imwrite(str(output_dir / f"{args.chick_id}_leg.jpg"), frame)
            print("Saved leg image")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
