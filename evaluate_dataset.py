from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2

from vision import ROI, compute_mean_gray


HEAD_SPOT_INFERRED = {"A": "Female", "E": "Female", "C": "Male"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the chick sexing prototype against the thesis dataset.")
    parser.add_argument("--csv", type=Path, default=Path("docs/pbr_chicks_dataset.csv"), help="Path to the thesis CSV file.")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional root directory containing leg images for MGV verification.",
    )
    return parser.parse_args()


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def wld_from_lengths(primary: float, covert: float) -> float:
    return primary - covert


def predict_from_rules(wld: float, head_spot: str, mgv: float) -> str:
    votes: list[str] = ["Female" if wld >= 3.8 else "Male"]

    if head_spot in HEAD_SPOT_INFERRED:
        votes.append(HEAD_SPOT_INFERRED[head_spot])

    votes.append("Female" if mgv < 136.0 else "Male")

    counts = Counter(votes)
    if len(counts) == 1:
        return votes[0]
    return counts.most_common(1)[0][0]


def predict_by_trait(wld: float, head_spot: str, mgv: float) -> dict[str, str | None]:
    return {
        "wld": "Female" if wld >= 3.8 else "Male",
        "head_spot": HEAD_SPOT_INFERRED.get(head_spot),
        "mgv": "Female" if mgv < 136.0 else "Male",
    }


def find_image(image_root: Path, chick_id: str) -> Path | None:
    normalized_id = str(int(chick_id))
    padded_3 = normalized_id.zfill(3)
    padded_4 = normalized_id.zfill(4)

    candidates = [
        *image_root.rglob(f"*Legs{padded_4}.*"),
        *image_root.rglob(f"*Legs{padded_3}.*"),
        *image_root.rglob(f"*{padded_4}*leg*.*"),
        *image_root.rglob(f"*{padded_3}*leg*.*"),
    ]

    for candidate in candidates:
        if candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            return candidate
    return None


def evaluate(rows: Iterable[dict[str, str]], image_root: Path | None) -> None:
    total = 0
    correct_wld = 0
    correct_head = 0
    head_total = 0
    correct_mgv = 0
    correct_combo = 0
    strict_agreement = 0
    wld_formula_mismatches = 0
    mgv_image_matches = 0
    mgv_image_total = 0

    rows = list(rows)
    if not rows:
        print("No rows found in the CSV. Restore the dataset file or point --csv at a populated file.")
        return

    for row in rows:
        total += 1
        verified = row["Verified_Sex"].strip()
        head_spot = row["Head_Spot"].strip()
        primary = float(row["Primary_Feather_cm"])
        covert = float(row["Covert_Feather_cm"])
        recorded_wld = float(row["WLD_cm"])
        recorded_mgv = float(row["Mean_Gray_Value"])

        computed_wld = wld_from_lengths(primary, covert)
        if abs(computed_wld - recorded_wld) > 1e-6:
            wld_formula_mismatches += 1

        wld_pred = "Female" if recorded_wld >= 3.8 else "Male"
        head_pred = HEAD_SPOT_INFERRED.get(head_spot)
        mgv_pred = "Female" if recorded_mgv < 136.0 else "Male"
        combo_pred = predict_from_rules(recorded_wld, head_spot, recorded_mgv)

        if wld_pred == verified:
            correct_wld += 1

        if head_pred is not None:
            head_total += 1
            if head_pred == verified:
                correct_head += 1

        if mgv_pred == verified:
            correct_mgv += 1

        if combo_pred == verified:
            correct_combo += 1

        trait_predictions = predict_by_trait(recorded_wld, head_spot, recorded_mgv)
        if len({value for value in trait_predictions.values() if value is not None}) == 1:
            strict_agreement += 1

        if image_root is not None:
            image_path = find_image(image_root, row["ID"].strip())
            if image_path is not None:
                image = cv2.imread(str(image_path))
                if image is not None:
                    mgv_image_total += 1
                    computed_mgv = compute_mean_gray(image, ROI(0, 0, image.shape[1], image.shape[0]))
                    if abs(computed_mgv - recorded_mgv) <= 0.5:
                        mgv_image_matches += 1

    print(f"Rows evaluated: {total}")
    print(f"WLD formula check mismatches: {wld_formula_mismatches}")
    print(f"WLD rule accuracy: {correct_wld}/{total} ({correct_wld / total:.1%})")
    if head_total:
        print(f"Head spot accuracy on informative categories: {correct_head}/{head_total} ({correct_head / head_total:.1%})")
    print(f"MGV rule accuracy: {correct_mgv}/{total} ({correct_mgv / total:.1%})")
    print(f"Strict consensus count: {strict_agreement}/{total} ({strict_agreement / total:.1%})")
    print(f"Combined trait accuracy (majority vote): {correct_combo}/{total} ({correct_combo / total:.1%})")

    if image_root is not None:
        print(f"MGV image matches: {mgv_image_matches}/{mgv_image_total} ({(mgv_image_matches / mgv_image_total) if mgv_image_total else 0:.1%})")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.csv)
    evaluate(rows, args.image_root)


if __name__ == "__main__":
    main()