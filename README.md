# Face Match App

Face Match App detects a face independently in two photographs, creates normalized 512-dimensional InsightFace embeddings, and compares them with cosine similarity. Uploads and embeddings remain in memory.

## Requirements

- Windows and Python 3.11.9
- CPU only; NVIDIA GPU, CUDA, and cuDNN are not required or used
- `models/buffalo_l/det_10g.onnx`
- `models/buffalo_l/w600k_r50.onnx`

The app loads those exact local files and never downloads models.

## Install and run

```bat
cd /d D:\face_compare
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The default threshold is `0.50`. Scores at or above it produce `MATCH`. Cosine similarity is an uncalibrated model score, not a probability. For multiple-face photos, the largest detected face is selected and a warning is displayed.
