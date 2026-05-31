from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from evaluate_dataset import HEAD_SPOT_INFERRED, predict_from_rules
from vision import ROI, compute_mean_gray, load_image_from_bytes, normalize_roi


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
LEG_NAME_HINTS = ("leg", "legs")


@dataclass(frozen=True)
class FolderResult:
    chick_id: str
    folder_sex: str | None
    image_path: Path | None
    image_count: int
    status: str
    mgv: float | None
    head_spot: str | None
    wld: float | None
    predicted_sex: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-check chick drive images for leg MGV and trait-based voting.")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/drive_images/PBR Data Profile"),
        help="Root folder containing chick subfolders.",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("docs/pbr_chicks_dataset.csv"),
        help="Thesis CSV containing WLD, head spot, and verified sex labels.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("reports/drive_image_check.csv"),
        help="Where to write the per-folder report.",
    )
    parser.add_argument(
        "--include-ambiguous",
        action="store_true",
        help="If set, process folders without an obvious leg filename by selecting the largest image.",
    )
    return parser.parse_args()


def load_label_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {row["ID"].strip(): row for row in rows}


def list_image_files(folder: Path) -> list[Path]:
    return sorted([path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS])


def select_leg_image(image_files: list[Path], include_ambiguous: bool) -> tuple[Path | None, str]:
    if not image_files:
        return None, "no_images"

    hinted = [path for path in image_files if any(hint in path.name.lower() for hint in LEG_NAME_HINTS)]
    if len(hinted) == 1:
        return hinted[0], "hinted_leg"
    if len(image_files) == 1:
        return image_files[0], "single_image"
    if hinted:
        return hinted[0], "multiple_leg_hints"

    if not include_ambiguous:
        return None, "ambiguous"

    best_path: Path | None = None
    best_area = 10**18
    best_size = 10**18
    for path in image_files:
        image = load_image_from_bytes(path.read_bytes())
        height, width = image.shape[:2]
        area = width * height
        size = path.stat().st_size
        if area < best_area or (area == best_area and size < best_size):
            best_area = area
            best_size = size
            best_path = path

    return best_path, "smallest_image_fallback" if best_path is not None else "ambiguous"


def evaluate_folder(folder: Path, labels: dict[str, dict[str, str]], include_ambiguous: bool) -> FolderResult:
    chick_id = folder.name.split(" - ", 1)[0].strip()
    row = labels.get(chick_id)
    folder_sex = row["Verified_Sex"].strip() if row else None
    head_spot = row["Head_Spot"].strip() if row else None
    wld = float(row["WLD_cm"]) if row else None

    image_files = list_image_files(folder)
    image_path, status = select_leg_image(image_files, include_ambiguous)
    mgv: float | None = None
    predicted_sex: str | None = None

    if image_path is not None:
        image = load_image_from_bytes(image_path.read_bytes())
        roi = normalize_roi(image, ROI(0, 0, image.shape[1], image.shape[0]))
        mgv = compute_mean_gray(image, roi)
        if wld is not None and head_spot is not None:
            predicted_sex = predict_from_rules(wld, head_spot, mgv)

    return FolderResult(
        chick_id=chick_id,
        folder_sex=folder_sex,
        image_path=image_path,
        image_count=len(image_files),
        status=status,
        mgv=mgv,
        head_spot=head_spot,
        wld=wld,
        predicted_sex=predicted_sex,
    )


def write_report(output_csv: Path, results: list[FolderResult]) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "ID",
            "Folder_Sex",
            "Image_Count",
            "Selected_Image",
            "Selection_Status",
            "Head_Spot",
            "WLD_cm",
            "MGV",
            "Predicted_Sex",
            "Matches_Label",
        ])
        for result in results:
            matches_label = ""
            if result.folder_sex is not None and result.predicted_sex is not None:
                matches_label = "yes" if result.folder_sex == result.predicted_sex else "no"
            writer.writerow([
                result.chick_id,
                result.folder_sex or "",
                result.image_count,
                str(result.image_path) if result.image_path is not None else "",
                result.status,
                result.head_spot or "",
                f"{result.wld:.2f}" if result.wld is not None else "",
                f"{result.mgv:.3f}" if result.mgv is not None else "",
                result.predicted_sex or "",
                matches_label,
            ])


def main() -> None:
    args = parse_args()
    labels = load_label_rows(args.labels_csv)

    folders = sorted([path for path in args.image_root.iterdir() if path.is_dir()])
    results = [evaluate_folder(folder, labels, args.include_ambiguous) for folder in folders]
    write_report(args.output_csv, results)

    processed = sum(1 for result in results if result.mgv is not None)
    matched = sum(1 for result in results if result.folder_sex is not None and result.predicted_sex == result.folder_sex)
    selectable = sum(1 for result in results if result.status != "ambiguous")

    print(f"Folders scanned: {len(results)}")
    print(f"Folders with a selected image: {processed}")
    print(f"Folders with a non-ambiguous selection: {selectable}")
    print(f"Trait-vote matches against folder sex: {matched}/{processed if processed else 1}")
    print(f"Report written to: {args.output_csv}")


if __name__ == "__main__":
    main()