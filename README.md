# Grove Vision AI V2 — Reusable Custom Object Detection Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HhVWfbYbgKM6rr3XczQdyZ51EOM3UhyD)

A hardware-verified Google Colab workflow to train **any custom object detection model** from a **Roboflow COCO dataset** and export a ready-to-flash **INT8 Arm Ethos-U55 Vela `.tflite`** model for the **Seeed Studio Grove Vision AI Module V2** (running stock **SenseCraft AI / SSCMA** firmware).

---

## Files
* `grove_vision_ai_v2_custom_trainer.ipynb` — Complete 8-step reusable Google Colab notebook.
* `README.md` — Setup, training, flashing, and troubleshooting guide.

---

## Why This Pipeline Works Reliably on Grove Vision AI V2
Standard `ModelAssistant` (`main` branch) exports fail or output corrupted boxes on real Grove Vision AI V2 hardware (`tflmtag2209_u55tag2205` / `2025.01.02` firmware) due to two incompatibilities that this notebook solves permanently:

1. **Genuine TensorFlow `TFLiteConverter` INT8 quantization:** Converts `PyTorch → ONNX → TensorFlow SavedModel → tf.lite.TFLiteConverter.from_saved_model()` (`TFLITE_BUILTINS_INT8`, per-channel weights, calibrated on real validation images) instead of `onnx2tf`'s experimental flatbuffer-direct path.
2. **Pinned `ethos-u-vela==4.4.1` (`COP1` legacy Ethos-U55 core):** Avoids Vela `5.0+` Regor compatibility issues while preserving `numpy==2.2.6` and `flatbuffers==25.12.19` with zero pip conflicts.
3. **Roboflow supercategory stripping + hard-negative background training:** Automatically strips Roboflow's dummy `id: 0` supercategory (preventing off-by-one SenseCraft AI labels), auto-detects your class names, and optionally adds non-target background images (`0` boxes) with `loss_obj_weight=3.0` so the board doesn't false-trigger on indoor rooms, walls, furniture, people, or trees.

---

## Quick Start (Google Colab)

### 1. Export Your Dataset from Roboflow
1. Open your dataset version in **Roboflow** and click **Export Dataset**.
2. Choose Format: **`COCO`** *(plain COCO — not YOLOv5 PyTorch)*.
3. Choose **"Show download code"** and copy the raw download URL (looks like `https://app.roboflow.com/ds/XXXXXXXX?key=YYYYYYYY` or `https://universe.roboflow.com/ds/...`).

### 2. Run the Colab Notebook
1. Upload `grove_vision_ai_v2_custom_trainer.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Set the GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run **Step 1**:
   * Paste your Roboflow COCO URL into `ROBOFLOW_COCO_ZIP_URL` (or leave it empty and paste it when prompted).
   * Set `PROJECT_NAME` (used for the final downloaded `.tflite` filename).
   * Leave `CUSTOM_CLASS_FILTER` blank to auto-detect all classes in your dataset (or specify a comma-separated subset).
4. Run **Steps 2 to 8** in order.
   * **Step 6** verifies ONNX FP32 vs. genuine TensorFlow INT8 parity before compiling with `ethos-u-vela 4.4.1`.
   * **Step 7** prints a **Firmware Threshold Sweep** table showing detection recall vs. background false positives at `50% / 60% / 70% / 80%`.
   * **Step 8** downloads `<PROJECT_NAME>_swift_yolo_<IMG_SIZE>_int8_vela.tflite` and prints the exact SenseCraft AI `ID → Label` table.

---

## Flashing to Grove Vision AI V2 (SenseCraft AI)
1. Connect your **Grove Vision AI V2** (with camera ribbon attached) to your PC via USB-C.
2. Open **SenseCraft AI** (`https://sensecraft.seeed.cc/ai/device/local/32`) or **SenseCraft Web Toolkit** (`https://seeed-studio.github.io/SenseCraft-Web-Toolkit/`) in Chrome or Edge.
3. Click **Connect** and pick your board's USB serial port *(install the CH343 driver if Windows does not detect the port)*.
4. Click **Upload Model / Upload Custom AI Model**:
   * **Model File:** Select `<PROJECT_NAME>_swift_yolo_224_int8_vela.tflite`.
   * **Labels:** Enter the exact `ID 0, 1, 2...` class names printed at the end of Step 8.
5. Click **Send Model** (flashing takes ~2–4 minutes).
6. Set **Confidence Threshold** to the sweet spot from Step 7's sweep table (typically **`60–75`**) and **IoU Threshold** to **`45`**.

---

## Configuration Reference (Step 1 Form)

| Parameter | Default | Recommendation |
| :--- | :--- | :--- |
| `IMG_SIZE` | `224` | `224` for higher accuracy (~15–20 FPS); `192` for maximum speed (~30+ FPS). |
| `WIDEN_FACTOR` | `0.25` | `0.25` (~1.5M params, ~1.7 MB Vela) gives far better accuracy & fewer false positives than `0.15` (0.7M). |
| `LOSS_OBJ_WEIGHT` | `3.0` | Compensates for Swift-YOLO's `(imgsz/640)²` objectness scaling; keeps empty-background scores near zero. |
| `EPOCHS` | `180` | `150–200` recommended for `widen_factor=0.25` (Step 6 always exports the best validation mAP checkpoint). |
| `MERGE_TEST_INTO_TRAIN` | `True` | Boosts training size if your Roboflow export has a large `test/` split, while keeping `valid/` untouched. |
| `ADD_BACKGROUND_NEGATIVES` | `True` | Strongly recommended if your Roboflow dataset has `0` null/background images. Disable if your dataset already has plenty of site-specific empty images. |
| `SAVE_TO_GDRIVE` | `False` | Set `True` to auto-backup the final `_vela.tflite` to Google Drive in case the Colab tab disconnects. |

---

## Deployment Tips
* **Multi-frame confirmation (recommended on host MCU):** When reading detections over UART/I2C on an Arduino or XIAO ESP32, require **3–5 consecutive frames** above your chosen confidence threshold before triggering alarms/relays to filter out any 1-frame motion blur.
* **Custom site negatives:** If a specific object in your deployment area triggers false positives, add 30–50 empty photos of that scene as **null (unannotated) images** in your Roboflow dataset and re-run the notebook.
