# =========================
# Variables
# =========================
PYTHON=python3
ENV_NAME=venv
REQUIREMENTS=requirements.txt
VENV_PYTHON=$(ENV_NAME)/bin/python


# =========================
# 1. Setup environment
# =========================
setup:
	@echo "Checking virtual environment..."

	@if [ ! -d "$(ENV_NAME)" ]; then \
		echo "Creating virtual environment..."; \
		$(PYTHON) -m venv $(ENV_NAME); \
	else \
		echo "Virtual environment already exists."; \
	fi

	@echo "Checking installed dependencies..."
	@$(VENV_PYTHON) -m pip install --upgrade pip >/dev/null 2>&1

	@missing=$$($(VENV_PYTHON) -m pip list --format=freeze | grep -f $(REQUIREMENTS) -v); \
	if [ -n "$$missing" ]; then \
		echo "Installing missing dependencies..."; \
		$(VENV_PYTHON) -m pip install -r $(REQUIREMENTS); \
	else \
		echo "All dependencies already installed."; \
	fi

	@echo "Setup completed."


# =========================
# 2. Code Quality
# =========================
flake:
	@echo "Running flake8..."
	@$(PYTHON) -m flake8 model_pipeline.py main.py
	@echo "Linting completed."

lint:
	@echo "Running pylint..."
	@$(PYTHON) -m pylint model_pipeline.py main.py
	@echo "Linting completed."

format:
	@echo "Running black formatting..."
	@$(PYTHON) -m black model_pipeline.py main.py

security:
	@echo "Running Bandit security scan..."
	@$(VENV_PYTHON) -m bandit model_pipeline.py main.py
	@echo "Security scan completed."


# =========================
# 3. Unit tests
# =========================
test:
	@echo "Running unit tests with pytest..."
	@$(VENV_PYTHON) -m pytest
	@echo "Tests completed."


# =========================
# 4. Data Preparation
# =========================
data:
	@echo "Running data preparation..."
	@$(VENV_PYTHON) main.py --step prepare
	@echo "Data preparation completed."


# =========================
# 5. Training
# =========================
train:
	@echo "Running model training..."
	@$(VENV_PYTHON) main.py --step train
	@echo "Training completed."


# =========================
# 6. Evaluation
# =========================
evaluate:
	@echo "Evaluating the models..."
	@$(VENV_PYTHON) main.py --step evaluate
	@echo "Evaluation completed."


# =========================
# 7. Full pipeline
# =========================
pipeline:
	@echo "Running full pipeline..."
	@$(VENV_PYTHON) main.py --step full
	@echo "Pipeline run completed."


# =========================
# 8. Deployment placeholder
# =========================
deploy:
	@echo "Deploying model... (not implemented)"
	@echo "Deployment completed."


# =========================
# 9. Notebook
# =========================
.PHONY: notebook
notebook:
	@echo "Starting Jupyter Notebook..."
	@source $(ENV_NAME)/bin/activate && jupyter notebook


# =========================
# 10. API Server
# =========================
server:
	@echo "Starting FastAPI server..."
	$(ENV_NAME)/bin/uvicorn app:app --reload --host 127.0.0.1 --port 8000


# =========================
# 11. MLflow
# =========================
mlflow:
	@echo "Starting MLflow server in Docker..."
	docker run \
	  --name mlflow-server \
	  -p 5000:5000 \
	  -v $(PWD)/mlflow.db:/mlflow.db \
	  bentanfousk/mlflow-server:latest

stop-mlflow:
	@echo "Stopping MLflow server..."
	docker stop mlflow-server || true
	docker rm mlflow-server || true

# =========================
# Docker
# =========================
docker-build:
	@echo "Building Docker image..."
	docker build --no-cache -t breast-cancer-api .

docker-run:
	@echo "Running Docker container..."
	docker run -p 8000:8000 breast-cancer-api
