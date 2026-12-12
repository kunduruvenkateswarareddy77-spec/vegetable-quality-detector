# Vegetable Quality Checker (Fruits & Vegetable Quality Detector)

AI-powered freshness detection for fruits and vegetables using a **MobileNetV3-Small** classifier combined with OpenCV HSV spoilage masking and GLCM texture analysis, served via a modern FastAPI web interface (**Vegetable Quality Checker**) with the original Gradio interface preserved as an option.

## Features

- Binary quality classification: `Fresh` vs `Rotten` (`MobileNetV3-Small`) with automatic Heuristic CV fallback when `food_model.pth` is not yet trained
- Modern responsive **Vegetable Quality Checker** web UI (`Upload / URL`, `Live Camera`, `Sample Presets`, quality acceptability thresholds, ROI contour overlay, session history, and JSON report export)
- Original Gradio web app preserved via `--ui gradio`
- Training pipeline (`train_model.py`) for custom dataset retraining
- Heuristic spoilage visualization overlay for additional interpretability

## Project Structure

```text
Fruits-and-Vegetable-Quality-Detector-main/
├── app.py                               # FastAPI + Gradio (--ui gradio) entry point
├── train_model.py                       # MobileNetV3-Small training script
├── requirements.txt                     # Python dependencies
├── src/
│   ├── __init__.py
│   └── detection.py                     # Inference + OpenCV/GLCM heuristic analysis
├── static/
│   ├── index.html                       # Vegetable Quality Checker web UI
│   ├── styles.css                       # Responsive design system
│   ├── app.js                           # Interactive UI state & API client
│   └── samples/                         # Built-in sample presets
└── tests/
    └── test_app.py                      # Unit, API, and Gradio compatibility tests
# (model weights are not committed to GitHub; generate locally via training)
```

## Prerequisites

- Windows, macOS, or Linux
- Python 3.10+ (3.11 recommended for best package compatibility)
- `pip` installed and available in terminal

## 1) Environment Setup

From the project root:

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell)**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (CMD)**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS/Linux**
  ```bash
  source .venv/bin/activate
  ```

## 2) Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Dataset Configuration

The training script expects this dataset layout:

```text
Fruits_Vegetables_Dataset(12000)/
├── Fruits/
│   ├── FreshApple/
│   ├── RottenApple/
│   └── ...
└── Vegetables/
    ├── FreshTomato/
    ├── RottenTomato/
    └── ...
```

### Important

`train_model.py` currently uses a hardcoded dataset path in `DATASET_ROOT`.  
Before training, open `train_model.py` and verify that `DATASET_ROOT` matches your local machine path.

## 4) Train the Model

Run from project root:

```bash
python train_model.py
```

Training output:

- Creates `training_data/` as an internal training workspace
- Saves best checkpoint to `food_model_best.pth`
- Saves deployment model to `food_model.pth`
- Writes class names to `classes.txt`

## 5) Run the Application

If `food_model.pth` does not exist yet, run training first:

```bash
python train_model.py
```

Start the **Vegetable Quality Checker** web app (modern FastAPI UI):

```bash
python app.py
```

Or launch the classic Gradio interface:

```bash
python app.py --ui gradio
```

Run with explicit CLI options (recommended for evaluators):

```bash
python app.py --host 0.0.0.0 --port 7873
```

If that port is occupied, the app automatically falls back to the next free port and prints it in the terminal.
The default command also auto-opens the app in your browser (pass `--no-browser` to skip auto-open).

Then open:

- Local URL shown in terminal, e.g. [http://localhost:7873](http://localhost:7873)

## 6) How to Use

1. Open the app in your browser.
2. Choose **Upload / URL**, **Sample Presets**, or **Live Camera**.
3. Configure **Commercial Target Usage**, **Minimum Acceptable Freshness**, and **Defect Sensitivity Level** if needed.
4. Click **Analyze Image** (presets and file uploads analyze automatically).
5. Review:
   - Quality status, threshold Pass/Reject verdict, and diagnostic breakdown
   - Quantitative surface metrics (Freshness Score, Detected Spoilage %, Texture Smoothness, AI Confidence / Mode)
   - `Overlay`, `Original`, `Rot Mask`, and `ROI Box` views, or export a JSON report

## 7) Run Automated Tests

```bash
python -m unittest tests/test_app.py -v
```

## Troubleshooting

- **`ModuleNotFoundError`**: Re-activate `.venv` and run `pip install -r requirements.txt`.
- **App does not start on port 7873**: close other process using that port, then rerun `python app.py`.
- **Low accuracy on your custom images**:
  - ensure dataset classes are balanced
  - retrain with clean, diverse images
  - keep camera conditions similar between train/test data

## Notes for GitHub Submission

- Do not commit large local artifacts (`.venv`, cache folders, temp logs).
- Keep `README.md`, `requirements.txt`, and source code updated.
- If dataset is too large for GitHub, host it externally and add download instructions.
