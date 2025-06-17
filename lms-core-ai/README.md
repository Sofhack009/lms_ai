# Shiksha Sutram - AI-Powered Learning Management System

An intelligent Learning Management System leveraging Neural Networks and Large Language Models for student profiling, content recommendation, and personalized feedback.

## Setup Instructions

1. Clone the repository:
```bash
git clone https://github.com/your-org/shiksha-sutram-lms-ai-core.git
cd shiksha-sutram-lms-ai-core
```

2. Create and activate a virtual environment: [Optional]
```bash
cd lms-core-ai
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements/dev.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. Run the development server:
```bash
cd backend
uvicorn main:app --reload
```

## Train the Model

### ⚙️ Set Config (Optional)

Edit the file: `config/config.yaml` to update the following:

- `train_path`, `label_path`
- `input_dim`, `hidden_units`, etc.

## Run Training

```bash
PYTHONPATH=. python3 scripts/main.py
```

## Run FastAPI Inference Server
```bash
uvicorn fastapi_app.app:app --reload
```

## Test the Code [Optional]
```bash
pytest tests/
```

## Key Features

- **Student Profiling**: Neural network and LLM-based student profiling
- **Content Recommendation**: AI-powered content recommendation system
- **Feedback Generation**: Automated feedback using LLMs
- **RESTful API**: FastAPI-based backend with comprehensive endpoints
- **Modular Architecture**: Easily extensible and maintainable codebase
- **Testing**: Comprehensive test suite with pytest
- **Documentation**: Detailed API and model documentation

## Development Guidelines

1. **Code Style**: Follow PEP 8 guidelines
2. **Testing**: Write tests for all new features
3. **Documentation**: Update docs for API changes
4. **Version Control**: Use feature branches and PRs
5. **Environment**: Use virtual environments for development

