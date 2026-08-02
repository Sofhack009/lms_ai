# Shiksha-Sutram-LMS-AI-Core

## Overview

**Shiksha-Sutram-LMS-AI-Core** is an AI-driven personalized learning system. It includes:

* **Data processing & EDA** (`ss/lms/core/eda`)
* **Preprocessing & feature engineering** (`ss/lms/core/preprocess`)
* **Model training & versioning** (`ss/lms/core/model`)
* **Training performance reporting** (`ss/lms/core/metrics`)
* **FastAPI backend** (`lms-core-ai/backend/app`, `lms-core-ai/backend/api`)
* **Frontend demo** (`frontend/learning_management_debug.html`)

This README guides team members through development and production setups.

---

## Prerequisites

* Python 3.9+ installed
* `pip` or `venv` for virtual environments
* `git` for source control
* (Optional) Docker & Docker Compose for containerized deployment

---

## Development Setup

1. **Clone the repository**

   ```bash
   git clone https://your.repo.url/Shiksha-Sutram-LMS-AI-Core.git
   cd Shiksha-Sutram-LMS-AI-Core
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Linux/macOS
   .\.venv\Scripts\activate  # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # For tests and linting
   ```

4. **Configure environment variables** Create a `.env` file in `lms-core-ai/backend/app/`:

   ```ini
   PREDICTOR_CONFIG_PATH=../../config/config.yaml
   MODEL_DIR=./backend/dataset/models/checkpoints
   ```

5. **Prepare data**

   * Raw student responses: `dataset/raw/Stundent_Response_Sheet.xlsx`
   * Processed splits will be saved to `lms-core-ai/backend/dataset/processed/`

6. **Run EDA**

   ```bash
   # From project root
   python -m ss.lms.core.eda.student_profile_eda \
     --input dataset/raw/Stundent_Response_Sheet.xlsx \
     --output dataset/processed/weighted_scores.xlsx
   ```

7. **Run model training**

   ```bash
   # Using core CLI
   python -m ss.lms.core.model.trainer \
     --config config/config.yaml train
   ```

   * Models saved in `backend/dataset/models/checkpoints/model_vX.keras`
   * Performance reports in `reports/model_vX/`

8. **Start FastAPI server**

   ```bash
   # From project root
   cd lms-core-ai/backend
   uvicorn app.main:app --reload
   ```

   * Backend API available at `http://127.0.0.1:8000`
   * Swagger docs: `http://127.0.0.1:8000/docs`

9. **Open frontend demo**

   ```bash
   # In browser
   open frontend/learning_management_debug.html
   ```

   * This HTML uses the backend `/predict` API endpoint

---

## Running Tests

```bash
# From project root
pytest --maxfail=1 --disable-warnings -q
```

---

## Production Deployment

### Option A: Docker Compose

1. **Build and start containers**

   ```bash
   docker-compose up --build -d
   ```
2. **Verify services**

   * Backend: `http://<HOST>:8000`
   * Frontend: `http://<HOST>:8080`

### Option B: Gunicorn + Uvicorn Worker

1. **Install production dependencies**

   ```bash
   pip install gunicorn uvicorn
   ```
2. **Run Gunicorn**

   ```bash
   gunicorn app.main:app \
     --workers 4 --worker-class uvicorn.workers.UvicornWorker \
     --bind 0.0.0.0:80
   ```

---

## Environment Variables

| Name                    | Description                                 | Default                              |
| ----------------------- | ------------------------------------------- | ------------------------------------ |
| `PREDICTOR_CONFIG_PATH` | Path to YAML config file for model & labels | `config/config.yaml`                 |
| `MODEL_DIR`             | Directory for versioned model checkpoints   | `backend/dataset/models/checkpoints` |

---

## Tips & Troubleshooting

* **Missing dependencies**: ensure `.venv` is activated before running commands.
* **CUDA errors**: disable GPU or install matching CUDA/cuDNN versions.
* **Port conflicts**: change `uvicorn --port` or `gunicorn --bind` flags.

---

## Contributing

1. Create a feature branch: `git checkout -b feature/LMSDB-XX-description`
2. Commit changes with clear messages.
3. Push and open a Pull Request for review.

---

## License

MIT © Shiksha-Sutram Team
