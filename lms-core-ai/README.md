# Shiksha Sutram - AI-Powered Learning Management System

An intelligent Learning Management System leveraging Neural Networks and Large Language Models for student profiling, content recommendation, and personalized feedback.

## Project Structure

```
lms-core-ai/
├── backend/                    # FastAPI backend service
│   ├── api/                   # API endpoints and routers
│   │   ├── routes/           # Route handlers
│   │   │   ├── student.py    # Student profiling endpoints
│   │   │   ├── content.py    # Content recommendation endpoints
│   │   │   └── training.py   # Model training endpoints
│   │   └── dependencies.py   # Shared API dependencies
│   ├── core/                 # Core backend functionality
│   │   ├── config.py        # Application configuration
│   │   └── security.py      # Authentication and security
│   └── main.py              # FastAPI application entry point
│
├── ml_pipeline/              # Machine Learning Pipeline
│   ├── models/              # ML model implementations
│   │   ├── base.py         # Base model interface
│   │   ├── neural/         # Neural network models
│   │   │   ├── profiler.py # StudentProfilerNN implementation
│   │   │   └── trainer.py  # Model training utilities
│   │   └── llm/            # LLM-based models
│   │       ├── chat.py     # Chat analysis models
│   │       └── summarizer.py # Content summarization
│   ├── preprocessing/       # Data preprocessing
│   │   ├── base.py        # Base preprocessor interface
│   │   ├── text.py        # Text preprocessing
│   │   └── numerical.py   # Numerical feature processing
│   └── evaluation/         # Model evaluation
│       ├── metrics.py     # Custom evaluation metrics
│       └── visualizer.py  # Result visualization
│
├── services/                # Business logic and services
│   ├── student/            # Student-related services
│   │   ├── profiling.py   # Student profiling service
│   │   └── feedback.py    # Feedback generation
│   ├── content/           # Content-related services
│   │   ├── recommender.py # Content recommendation
│   │   └── analyzer.py    # Content analysis
│   └── llm/              # LLM service integrations
│       ├── openai.py     # OpenAI integration
│       └── huggingface.py # HuggingFace integration
│
├── utils/                  # Utility modules
│   ├── logging.py         # Custom logging configuration
│   ├── config.py          # Configuration management
│   └── data_utils.py      # Data processing utilities
│
├── tests/                 # Test suite
│   ├── unit/             # Unit tests
│   │   ├── models/       # Model tests
│   │   ├── services/     # Service tests
│   │   └── api/         # API endpoint tests
│   └── integration/      # Integration tests
│
├── notebooks/             # Jupyter notebooks
│   ├── eda/              # Exploratory data analysis
│   ├── experiments/      # Model experiments
│   └── tutorials/        # Usage tutorials
│
├── dataset/              # Data storage
│   ├── raw/             # Raw datasets
│   ├── processed/       # Processed datasets
│   └── models/          # Saved model artifacts
│
├── docs/                 # Documentation
│   ├── api/             # API documentation
│   ├── models/          # Model documentation
│   └── setup/           # Setup guides
│
├── requirements/         # Dependency management
│   ├── base.txt         # Base requirements
│   ├── dev.txt          # Development requirements
│   └── prod.txt         # Production requirements
│
├── .env.example         # Example environment variables
├── docker-compose.yml   # Docker compose configuration
├── setup.py            # Package setup script
└── README.md           # Project documentation
```

## Setup Instructions

1. Clone the repository:
```bash
git clone https://github.com/your-org/shiksha-sutram-lms-ai-core.git
cd shiksha-sutram-lms-ai-core
```

2. Create and activate a virtual environment:
```bash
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

## License

[Your License Here]
