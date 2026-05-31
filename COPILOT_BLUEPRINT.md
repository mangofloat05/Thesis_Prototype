# PBR-Check: Prototype Software Blueprint

## Project Overview
Build a localized, non-invasive chick gender identification prototype using computer vision and machine learning. 

## Tech Stack
* **Programming Language:** Python
* **Frontend/Interface:** Streamlit (for a fast, thesis-friendly UI)
* **Computer Vision:** OpenCV (to process images and extract metrics)
* **Machine Learning:** Scikit-learn (Decision Tree Classifier)
* **Storage:** Pandas / CSV (for logging results)

## Core Logic & Data Profile Rules
The system evaluates three traits. Wing Length Difference (WLD) is the primary determinant.
1. **Primary Trait (WLD - Wing Length Difference):**
   * Formula: Length of Primary Feather - Length of Covert Feather.
   * Female baseline: ~5.07 cm (Primary is longer).
   * Male baseline: ~2.54 cm (Primary and Covert are almost equal).
   * Rule: WLD >= 3.8 cm leans Female. WLD < 3.8 cm leans Male.
2. **Supplementary Trait 1 (Head Spot Type):**
   * Type A & E lean Female.
   * Type C leans Male.
   * Type B & D are neutral (50/50).
3. **Supplementary Trait 2 (Leg Pigmentation - Mean Gray Value):**
   * Extracted via OpenCV by converting the leg ROI to grayscale first, then calculating the average pixel intensity.
   * Female baseline: ~134.3 (Darker).
   * Male baseline: ~137.6 (Lighter).

## Implementation Steps for Copilot
Please guide me through building this application one step at a time. Do not write the entire application at once. Wait for my confirmation before moving to the next step.

* **Step 1: The Model (`model.py`)** - Write a Python script to train a simple `DecisionTreeClassifier` using dummy data that mimics the baselines above. Save the trained model using `joblib`.
* **Step 2: Computer Vision (`vision.py`)** - Write an OpenCV function that takes an uploaded image of a chick's leg, allows for a bounding box (ROI), converts it to grayscale, and calculates the Mean Gray Value (MGV).
* **Step 3: The Interface (`app.py`)** - Build the Streamlit interface. It needs inputs for Head Spot Type (dropdown) and Wing Length Difference (numeric input). It also needs an image uploader for the leg photo to run through OpenCV. 
* **Step 4: The Output** - Display the result exactly like this:
  * System Result: [Male-like profile / Female-like profile]
  * Confidence Level: [High / Moderate / Low] (Based on how many traits align)
  * Remarks: Result is based on descriptive trait profiling and requires validation.