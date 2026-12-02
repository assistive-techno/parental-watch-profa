# Parental Watch

A parental-control system for YouTube that classifies Indonesian comments and video titles into five categories: **Abusive**, **Criticism**, **Praise**, **Question**, and **Request**.

The core model is **IndoBERTweet + BiLSTM**, served through a FastAPI endpoint and consumed by an Android app that filters videos before they are played.

## Project Structure

```text
.
├── machine-learning/   # Training notebook and dataset
├── api/                # FastAPI inference server
└── mobile-app/         # Android app (Kotlin / Jetpack Compose)
```

## Components

### Machine Learning

`machine-learning/` contains the training notebook and the labeled dataset.

- **Dataset:** `machine-learning/dataset/dataset_final_merged_20260711_140655_EnglishLabel.csv`
  (25,257 Indonesian comments, 5 classes)
- **Model:** IndoBERTweet backbone + BiLSTM + classification head
- **Tokenizer:** `indolem/indobertweet-base-uncased`, max length 64
- **Interpretability:** SHAP token attribution

### API

`api/` is a FastAPI service that loads the exported ONNX model and classifies text.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/classify` | Classify a single text |
| `POST` | `/classify-batch` | Classify up to 40 texts in parallel |
| `GET` | `/health` | Server and model status |
| `GET` | `/` | Root / docker healthcheck |

Each response contains `label`, `confidence`, `is_offensive`, and `uncertain`.

**Run locally:**

```powershell
cd api
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

**Run with Docker:**

```powershell
cd api
docker compose up --build
```

The model is downloaded automatically from Hugging Face at startup if it is not present locally.

### Mobile App

`mobile-app/` is an Android app built with Kotlin and Jetpack Compose.

- Searches YouTube via the YouTube Data API v3.
- **Gate 1:** sends the video title to `/classify`.
- **Gate 2:** sends top and recent comments to `/classify-batch`; a video is blocked when the offensive ratio exceeds 20%.
- Falls back to a local keyword classifier when the server is unreachable.
- Caches results and stores watch history locally (Room).

The API base URL is configured in `mobile-app/app/src/main/java/com/example/parental_watch/network/ApiClient.kt`.

## Model

The trained model and tokenizer artifacts are available here:

**[Download model from Google Drive](https://drive.google.com/drive/folders/11VUsuKW1b8imGlzMyG6qxe7X_MxJ2L-o?usp=drive_link)**

> The label order used at inference must match the order used during training:
> `kasar`, `pertanyaan`, `pujian`, `permintaan`, `kritik`.

## Notes

- The dataset is imbalanced; apply class weighting and report the post-preprocessing distribution.
- Use a stratified split and a fixed seed when comparing models.
- Predictions are a screening aid, not a substitute for human moderation.
- Review the licenses of the dataset and pretrained models before use outside research.
