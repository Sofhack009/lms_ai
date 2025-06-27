![Build Status](https://img.shields.io/github/actions/workflow/status/your-org/shiksha-sutram-lms-ai-core/ci.yml?branch=main)
![Coverage](https://img.shields.io/codecov/c/gh/your-org/shiksha-sutram-lms-ai-core)
![License](https://img.shields.io/github/license/your-org/shiksha-sutram-lms-ai-core)

# Shiksha Sutram: AI-Powered LMS Core

> An intelligent Learning Management System leveraging Neural Networks and LLMs for student profiling, content recommendation, and personalized feedback.

## 🚀 Quick Start

```bash
# Clone and enter the repo
git clone https://github.com/your-org/shiksha-sutram-lms-ai-core.git
cd shiksha-sutram-lms-ai-core

# (Optional) Create virtual environment
python3 -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements/dev.txt

# Copy and configure environment variables
cp .env.example .env  # edit .env as needed

# Setup the project using setup.py
python setup.py develop

# Start backend server
cd backend && uvicorn main:app --reload

# Start inference API
uvicorn fastapi_app.app:app --reload
```

## 📝 Prerequisites

* Python 3.9+
* Docker & Docker Compose (optional)
* Git

## ⚙️ Configuration

1. Edit `config/config.yaml` to set paths (`train_path`, `label_path`), model hyperparameters, and checkpoint settings.
2. Update `.env` for database URLs, API keys, and other secrets.

## 📂 Project Structure

```
├── backend/                  # Core FastAPI backend
├── fastapi_app/             # Inference service
├── ml_pipeline/             # Training & evaluation scripts
├── config/                  # YAML configuration
├── dataset/                 # Raw and processed data
├── docs/                    # Architecture & model docs
├── notebooks/               # Exploratory analysis
├── services/                # LLM & recommendation modules
├── ss/                      # Core LMS AI library
├── tests/                   # Pytest suite
├── model_checkpoint.h5      # Trained model artifact
├── docker-compose.yml       # Orchestration for services
├── setup.py                 # Project installation script
└── README.md                # This document
```

## 🎯 Key Features

* **Student Profiling**: Neural Network + LLM-based profiling engine
* **Content Recommendation**: AI-driven learning path suggestions
* **Feedback Generation**: Automated feedback via LLMs
* **Inference API**: FastAPI endpoints for real-time predictions
* **Modular Design**: Clear separation of concerns (API, core lib, pipelines)
* **Testing & CI**: Pytest suite + GitHub Actions integration

## 📈 Roadmap

* [ ] TF Serving integration for scalable inference
* [ ] Batch-processing queue for high-throughput predictions
* [ ] UI dashboard for monitoring student progress
* [ ] Enhanced metrics & Prometheus exporters

## 🧪 Testing

Tests are implemented with pytest and pytest-cov.

Run all tests:

pytest tests/ --disable-warnings

Coverage report:

pytest --cov=backend --cov=ss --cov-report=term-missing

Key test modules:

tests/test_dataloader.py: Verifies data loading, normalization, batching.

tests/test_model.py & test_model_factory.py: Model-building and forward-pass.

tests/test_trainer.py: Trainer behavior.

tests/test_api.py: FastAPI unit tests covering prediction, profile, and learning-path routes.

tests/test_integration_predict.py: End-to-end profile analysis integration tests.

Aim for 80%+ coverage on core ML and API layers.

```

## 🤝 Contributing

1. Fork the repo and create a branch (`feature/XYZ`)
2. Commit your changes and push to your working branch.
3. Open a Pull Request against `feature/development` and request a review

Please follow our [Code of Conduct](docs/code_of_conduct.md) and review the [Contributing Guidelines](docs/contributing.md).

## 📞 Contact & License

For questions or support, reach out to team memeber on slack, jira.