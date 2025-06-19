.PHONY: setup-dev setup-prod run-dev run-prod clean clean-frontend

# Development setup
setup-dev:
	python -m venv .venv
	.venv\Scripts\activate && pip install -r requirements.txt
	cd frontend && npm install

# Production setup
setup-prod:
	python -m venv .venv
	.venv\Scripts\activate && pip install -r requirements.txt
	cd frontend && npm install && npm run build

# Run development environment
run-dev:
	@echo "Starting development servers..."
	@echo "Backend server running at http://localhost:8000"
	@echo "Frontend server running at http://localhost:3000"
	@start cmd /k "cd backend && .venv\Scripts\activate && uvicorn main:app --reload --host 0.0.0.0 --port 8000"
	@start cmd /k "cd frontend && npm start"

# Run production environment
run-prod:
	@echo "Starting production servers..."
	@echo "Backend server running at http://localhost:8000"
	@echo "Frontend server running at http://localhost:3000"
	@start cmd /k "cd backend && .venv\Scripts\activate && uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4"
	@start cmd /k "cd frontend && npm run build && serve -s build"

# Clean up
clean:
	rm -rf .venv
	rm -rf frontend/node_modules
	rm -rf frontend/build
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete

# Clean and reinstall frontend
clean-frontend:
	@echo "Cleaning frontend dependencies..."
	cd frontend && rm -rf node_modules package-lock.json
	cd frontend && npm cache clean --force
	cd frontend && npm install

# Help
help:
	@echo "Available commands:"
	@echo "  make setup-dev       - Set up development environment"
	@echo "  make setup-prod      - Set up production environment"
	@echo "  make run-dev         - Run development servers"
	@echo "  make run-prod        - Run production servers"
	@echo "  make clean           - Clean up all generated files"
	@echo "  make clean-frontend  - Clean and reinstall frontend dependencies" 