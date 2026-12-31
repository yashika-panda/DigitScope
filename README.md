# DigitScope — ML reliability studio

An AI-assisted, local end-to-end ML prototype for handwritten **single-digit** recognition with live predictions, model comparison, uncertainty review, pixel occlusion explainability, nearest training examples, and a feedback-backed monitoring dashboard.

## Run on Windows (Python 3.11+)

Extract the ZIP, open the DigitScope folder, and double-click `run-windows.bat`, or in the VS Code terminal:

```powershell
.\run-windows.bat
```

Wait for the server to start, then open **http://127.0.0.1:8001**. This port differs from ProjectLens (8000), so both apps can run at once. Dependencies download on the first launch. No API keys, external dataset download, GPU or cloud account required. The classifiers train on startup using a real bundled dataset. If port 8001 is already occupied, use ` .\.venv\Scripts\python.exe -m uvicorn app:app --port 8002 ` instead.

## Demo

1. In **Inference lab**, load a held-out test sample and run the prediction. Inspect class probabilities, training examples and pixel occlusion map.
2. Draw a single digit with the mouse or touch, then predict. The canvas crops the digit, fits it into an 8x8 grid, and generates normalized grayscale pixels.
3. Try **Shift sample**; the shifted image may trigger review because the shape is farther from training data. Review is a heuristic and not every altered image is rejected.
4. Give the true label to record feedback.
5. In **Model benchmark**, compare logistic regression, random forest and RBF SVM. Champion is selected by validation macro F1 only. Inspect held-out test accuracy and confusion matrices.
6. In **Monitoring**, see prediction counts, review rate, confidence, latency, and accuracy calculated only on predictions with explicit feedback labels.

## ML pipeline

- Dataset: scikit-learn `load_digits`, 1,797 labeled 8×8 images of handwritten digits 0–9, from the UCI optical recognition of handwritten digits data.
- Normalization to [0,1]; deterministic stratified split: 1,257 training / 270 validation / 270 test samples, seed 42.
- Models: regularized logistic regression and RBF SVM with feature scaling fitted only on training samples, plus random forest. The validation macro F1 chooses the champion. Held-out test metrics are reported separately.
- Inference: class probabilities; review if max probability below .75 or nearest-training-image distance greater than the 97th percentile of validation nearest-neighbor distance.
- Explainability: one-pixel-at-a-time black occlusion measures change in predicted-class probability; three nearest training images provide visual context.
- Monitoring: SQLite persists timestamp, predicted digit, probability, review flag, latency, distance, source and optional user label. No drawing image is saved. Feedback updates the monitoring metrics, not model training.
- FastAPI REST API plus vanilla HTML/CSS/JS.
- The held-out test data comes from the same dataset; test accuracy does not establish reliable performance on new handwriting. Drawing styles, stroke width, and normalization differ, so the canvas may make mistakes. Probabilities are not guaranteed calibrated confidence. Occlusion is sensitivity, not causal explanation. This is a local educational prototype, not a production OCR or high-stakes decision system.

## APIs

At http://127.0.0.1:8001/docs:
- GET /api/metrics
- GET /api/sample?digit=5
- POST /api/predict {pixels:[64 normalized values],source:"drawing"}
- POST /api/feedback/{prediction_id} {label:5}
- GET /api/monitor

Run tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Extend the project yourself

Compare the review threshold on held-out validation samples, collect your own consented drawings and manually label them, test the real drawing distribution separately, or add a model-card page with documented limitations. Explain the differences between the training, validation and test datasets before presenting the project. The UI, model training and evaluation were designed with AI assistance; claim only the work and experiments you personally complete and understand.
