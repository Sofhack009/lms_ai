## Makefile

This Makefile streamlines development and production tasks, supporting version-tagged artifacts.

````makefile
# Makefile for Shiksha-Sutram-LMS-AI-Core

# Variables (override via CLI):
MODEL_VERSION ?= v1
PYTHON = python
PIP = pip
VENV_DIR = .venv
NODE_CMD = npm
UI_DIR = frontend
BACKEND_DIR = lms-core-ai/backend

targets: help

#################################
# Setup
#################################

# Setup development environment
setup-dev:
	$(PYTHON) -m venv $(VENV_DIR)
	. $(VENV_DIR)/bin/activate && $(PIP) install -r requirements.txt -r requirements-dev.txt
	cd $(UI_DIR) && $(NODE_CMD) install

# Setup production environment (build assets)
setup-prod: setup-dev
	cd $(UI_DIR) && $(NODE_CMD) install && $(NODE_CMD) run build

#################################
# Run
#################################

# Run backend and frontend for development
run-dev:
	@echo "Starting backend on http://localhost:8000"
	@cd $(BACKEND_DIR) && . $(VENV_DIR)/bin/activate && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 &
	@echo "Starting frontend on http://localhost:3000"
	@cd $(UI_DIR) && $(NODE_CMD) start

# Run production servers
run-prod:
	@echo "Deploying backend on port 8000"
	@cd $(BACKEND_DIR) && . $(VENV_DIR)/bin/activate && uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4 &
	@echo "Serving frontend build"
	serve -s $(UI_DIR)/build

#################################
# Clean
#################################

clean:
	rm -rf $(VENV_DIR)
	rm -rf $(UI_DIR)/node_modules
	rm -rf $(UI_DIR)/build
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

#################################
# Help
#################################

help:
	@echo "Available make targets:"
	@echo "  setup-dev    - Create venv, install deps, install UI"
	@echo "  setup-prod   - Build UI after setup-dev"
	@echo "  run-dev      - Launch backend & frontend dev servers"
	@echo "  run-prod     - Launch servers in production mode"
	@echo "  clean        - Remove virtualenv, caches, builds"
"```

````
# End of Makefile