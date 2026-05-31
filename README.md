# PBR-Check Prototype

## Overview
Prototype for non-invasive chick gender identification using three photos per chick and trait-based profiling.

## Measurement Definitions
- Wing Length Difference (WLD) is computed as `Primary Feather Length - Covert Feather Length`.
- Mean Gray Value (MGV) is computed from the leg image after converting the selected ROI to grayscale with OpenCV, then averaging the pixel intensities.
- Head spot type is a manual categorical input (`A` to `E`) used as a supplementary trait.

## Setup
```powershell
python -m pip install -r requirements.txt
```

## Capture images (optional)
Use a webcam or USB camera to capture head, wing, and leg images.

```powershell
python capture.py --chick-id CHICK001
```

Images are saved to `data/captures/CHICK001/` as:
- `CHICK001_head.jpg`
- `CHICK001_wing.jpg`
- `CHICK001_leg.jpg`

## Run the app
```powershell
streamlit run app.py
```

In the app, you can switch between file upload and camera capture for each image.

## Validate Against the Dataset
Run the built-in evaluation script to compare the current trait rules against the thesis CSV in `docs/`.

```powershell
python evaluate_dataset.py --csv docs/pbr_chicks_dataset.csv
```

Optional: add `--image-root "data/drive_images/PBR Data Profile"` to compare the recorded MGV values against the corresponding leg images when they can be matched.

## Batch Check Drive Images
To scan the Drive export folders and generate a per-folder report:

```powershell
python batch_check_drive_images.py --image-root "data/drive_images/PBR Data Profile" --labels-csv docs/pbr_chicks_dataset.csv
```

If you want ambiguous folders to still be processed, add `--include-ambiguous`.

## Notes
- The app uses the leg image to compute Mean Gray Value (MGV).
- Wing Length Difference (WLD) and Head Spot Type are manual inputs.
- The model in `models/chick_sex_tree.joblib` is trained from dummy baselines.
