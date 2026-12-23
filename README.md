# Legal Judgment Predictor

A research-oriented machine-learning application that classifies legal documents as **ACCEPT** or **REJECT**. It combines a Streamlit interface with a FastAPI inference service and a hierarchical classifier built on `law-ai/InLegalBERT`.

> **Important:** This is an experimental classification tool, not legal advice or a substitute for review by a qualified legal professional. Its predictions may be incorrect or biased.

## Features

- Predict one document at a time, either by pasting text or uploading `.txt`, `.pdf`, or `.docx`.
- Upload a CSV with a `text` column, classify each row, and download the results.
- Request a LIME explanation for a single prediction.
- Call the same capabilities through a FastAPI REST API.
- Train and evaluate the model on the `Exploration-Lab/IL-TUR` dataset configuration used by the training script.

## Architecture

```mermaid
flowchart LR
    User --> UI["Streamlit UI<br/>frontend.py"]
    UI -->|HTTP requests| API["FastAPI API<br/>app.py"]
    API --> Prep["Text cleanup and<br/>head/middle/tail chunking"]
    Prep --> Model["InLegalBERT encoder<br/>+ chunk attention"]
    Model --> API
    API -->|prediction / confidence / explanation| UI
    Train["train_legal.py"] -->|fine-tuned state_dict| Weights["best_model.pt"]
    Weights --> API
    HF["Hugging Face model and dataset"] --> Train
    HF --> API
```

The API loads the fine-tuned weights and the base InLegalBERT encoder at startup. Preprocessing cleans boilerplate and divides long documents into 512-token chunks (50-token overlap), with a maximum of 16 chunks. If a document exceeds that capacity, the preprocessor selects from its head, middle, and tail. The model encodes each chunk, applies attention across chunk representations, combines mean and maximum pooling, and predicts one of two labels. The training label mapping is `0 = REJECT`, `1 = ACCEPT`. The API labels confidence above `0.75` as `High Confidence`; lower scores are `Needs Review`. LIME explanations use 10 features and 50 perturbed samples.

## Technology

| Area | Technologies |
|---|---|
| Language | Python |
| Model and inference | PyTorch, Transformers, InLegalBERT |
| API | FastAPI, Pydantic, Uvicorn |
| User interface | Streamlit |
| Explainability | LIME |
| Document and tabular input | PyPDF2, python-docx, pandas |
| Training and evaluation | Hugging Face Datasets, NumPy, SciPy, NLTK, scikit-learn, Matplotlib, Seaborn, tqdm |
| Containers | Docker, Docker Compose |

The Dockerfiles use Python 3.11. Python 3.11 is also the recommended local version.

## Project layout

```text
.
├── app.py                    # FastAPI application and API endpoints
├── frontend.py               # Streamlit UI and file/CSV handling
├── train_legal.py            # Dataset loading, training, evaluation, reports
├── test_inference.py         # Manual inference smoke test
├── .gitignore                # Local secrets, weights, caches, and generated-file exclusions
├── requirements.txt          # UI and inference dependencies
├── requirements-training.txt # Additional training dependencies
├── Dockerfile.api            # API image definition
├── Dockerfile.ui             # UI image definition
├── docker-compose.yml        # Local two-service deployment
└── model/
    ├── __init__.py
    ├── model.py              # Hierarchical model architecture/configuration
    ├── predict.py            # Model loading, prediction, LIME explanation
    └── preprocess.py         # Text cleanup, tokenizer, chunking
```

Training outputs are written to `inlegalbert_sota_extended/` by default. The trained checkpoint is not included in this repository.

## Prerequisites

- Python 3.11 (recommended; used by the Dockerfiles).
- Network access to download the base model and, for training, the dataset from Hugging Face.
- A trained `best_model.pt` state dictionary to run inference.
- Docker with the Compose plugin, if using the container workflow.
- For model training, CUDA is effectively required by the current script. It selects CPU when CUDA is unavailable, but the final evaluation unconditionally resets CUDA memory statistics, so a CPU-only training run may fail at that stage.

## Setup

### Inference and UI

From the project root, create and activate a virtual environment, then install the application dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Training dependencies

To install the additional packages used by the training/evaluation script:

```powershell
python -m pip install -r requirements-training.txt
```

`requirements-training.txt` includes `requirements.txt`; installing it is sufficient for training and inference.

## Model checkpoint

The repository does not contain model weights. The inference service and smoke-test script look for `best_model.pt` in the project root. Training saves its best state dictionary at:

```text
inlegalbert_sota_extended/best_model.pt
```

After training, copy it into the expected location:

```powershell
Copy-Item .\inlegalbert_sota_extended\best_model.pt .\best_model.pt
```

On macOS or Linux:

```bash
cp ./inlegalbert_sota_extended/best_model.pt ./best_model.pt
```

The checkpoint is ignored by Git because model weights are large generated artifacts. Keep it in local storage or publish it through an appropriate model-artifact hosting solution; do not commit it accidentally.

## Run locally

With dependencies installed and `best_model.pt` in the project root, start the API and UI in separate terminals:

```powershell
python -m uvicorn app:app --reload
```

```powershell
python -m streamlit run frontend.py
```

Open the Streamlit URL printed by the command (normally `http://localhost:8501`). The API root is `http://localhost:8000/` and its interactive OpenAPI page is `http://localhost:8000/docs`.

## Run with Docker Compose

First make sure `best_model.pt` exists in the project root as described above. Then, from the project root:

```powershell
docker compose up --build
```

- UI: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`

Stop the services with `Ctrl+C`; run `docker compose down` to remove the stopped containers. The API image copies the checkpoint into the image, so rebuild after replacing the weights. Docker Compose does not provide a GPU configuration in the current files.

## Configuration

No `.env` file or dotenv loader is used by the application. These environment variables are read directly:

| Variable | Used by | Purpose |
|---|---|---|
| `FASTAPI_URL` | `frontend.py` | Full prediction endpoint URL. Defaults to `http://localhost:8000/predict`; Compose sets it to the API service address. |
| `HF_TOKEN` | `train_legal.py` | Optional Hugging Face token used for login during training. The script proceeds without it if omitted. |

For local UI/API use, the default `FASTAPI_URL` works when the API is listening on port 8000. If the services are on different hosts or ports, set it to the reachable API `/predict` URL before starting Streamlit. Do not put credentials in source control.

## Usage

In the UI, enter or upload a document under **Single Document** and select **Predict Outcome**. For batch prediction, upload a CSV containing a `text` column under **Batch Processing**. The output adds `prediction`, `confidence`, and `status` columns.

## API

All endpoints are defined in `app.py`. The model must finish loading before prediction requests can be served.

### `GET /`

Health/status response:

```powershell
Invoke-RestMethod -Uri 'http://localhost:8000/' -Method Get
```

Example response:

```json
{
  "status": "ok",
  "message": "Legal Judgment Prediction API is running."
}
```

### `POST /predict`

Request:

```powershell
Invoke-RestMethod -Uri 'http://localhost:8000/predict' -Method Post `
  -ContentType 'application/json' `
  -Body (@{ text = 'The appeal is accordingly dismissed.' } | ConvertTo-Json)
```

Request body:

```json
{
  "text": "The appeal is accordingly dismissed."
}
```

Example response shape:

```json
{
  "prediction": "REJECT",
  "confidence": 0.81,
  "status": "High Confidence",
  "inference_time_ms": 123.45
}
```

The prediction and numeric values above are illustrative, not measured results.

### `POST /predict_batch`

Request:

```powershell
Invoke-RestMethod -Uri 'http://localhost:8000/predict_batch' -Method Post `
  -ContentType 'application/json' `
  -Body (@{ texts = @('First legal document text', 'Second legal document text') } | ConvertTo-Json)
```

Request body:

```json
{
  "texts": ["First legal document text", "Second legal document text"]
}
```

Response:

```json
{
  "results": [
    {"prediction": "REJECT", "confidence": 0.81, "status": "High Confidence"},
    {"prediction": "ACCEPT", "confidence": 0.63, "status": "Needs Review"}
  ]
}
```

The values above illustrate the response shape only; they are not measured model results. Empty items are returned as `UNKNOWN` with status `Empty Text`; per-item inference failures are returned as `ERROR`.

### `POST /explain`

Send the same `{"text": "..."}` request shape as `/predict`:

```powershell
Invoke-RestMethod -Uri 'http://localhost:8000/explain' -Method Post `
  -ContentType 'application/json' `
  -Body (@{ text = 'The appeal is accordingly dismissed.' } | ConvertTo-Json)
```

The response is `{"html_explanation": "..."}` with LIME-generated HTML. Explanation generation performs multiple inferences and can take longer than a standard prediction.

Empty input is rejected with HTTP 400; requests made before the model is loaded receive HTTP 503. The API currently has no authentication or request-size/rate limiting configured and is intended for local or otherwise appropriately protected deployment.

## Training and evaluation

Run from the project root after installing `requirements-training.txt`:

```powershell
python train_legal.py
```

The script loads `Exploration-Lab/IL-TUR` using the `cjpe` configuration, joins the single/multi training and development splits, and uses the test split for final evaluation. It fine-tunes `law-ai/InLegalBERT`, saves the best state dictionary and evaluation artifacts under `inlegalbert_sota_extended/`, and prints classification and resource metrics. Training may take substantial time and memory; no benchmark results are included in this repository.

**Network security note:** training uses Truststore to enable normal TLS certificate verification with the operating-system trust store. The dataset loader passes `trust_remote_code=True`, which permits remote dataset Python code to execute if the selected revision provides it. The current call does not pin the dataset's `script` revision; the IL-TUR dataset card documents that revision separately. Review the loader code before selecting a script-based revision.

## Testing

`test_inference.py` is a manual smoke test, not a pytest suite. With the checkpoint in the project root and dependencies installed, run:

```powershell
python test_inference.py
```

It loads the model on CPU and runs four sample documents. It also requires downloading/caching the base InLegalBERT model if it is not already available locally. There are no separate automated test files in the current project.

## Results, demos, and licensing

- **Metrics:** none are committed. The training script calculates metrics and writes reports when a training run completes.
- **Screenshots/demo:** none are currently included.
- **License:** no license file is present; no license is implied by this README.

## Contributing

Keep changes focused, preserve the current model/API behavior unless a change is intentional, and document any new configuration or dependencies. Before opening a pull request, run the inference smoke test when the model checkpoint is available and describe any validation that could not be performed.

## References

- [InLegalBERT model card](https://huggingface.co/law-ai/InLegalBERT)
- [IL-TUR dataset](https://huggingface.co/datasets/Exploration-Lab/IL-TUR)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://docs.streamlit.io/)
- [LIME](https://github.com/marcotcr/lime)
