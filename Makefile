# Suggestly Makefile
# Hybrid E-commerce Recommendation System

.PHONY: help install data train serve test clean lint format type-check

# Default target
help:
	@echo "Suggestly - Hybrid E-commerce Recommendation System"
	@echo "=================================================="
	@echo ""
	@echo "Available commands:"
	@echo "  make install     - Install dependencies with Poetry"
	@echo "  make data        - Generate sample data"
	@echo "  make train       - Train recommendation models"
	@echo "  make serve       - Start FastAPI server"
	@echo "  make test        - Run test suite"
	@echo "  make lint        - Run linting checks"
	@echo "  make format      - Format code with black"
	@echo "  make type-check  - Run type checking with mypy"
	@echo "  make clean       - Clean generated files"
	@echo ""

# Install dependencies
install:
	@echo "Installing dependencies with Poetry..."
	poetry install
	@echo "✅ Dependencies installed successfully!"

# Generate sample data
data:
	@echo "Generating sample data..."
	poetry run python -m suggestly.data_prep
	@echo "✅ Sample data generated!"

# Train models
train:
	@echo "Training recommendation models..."
	poetry run python -m suggestly.recommend
	@echo "✅ Models trained successfully!"

# Start API server
serve:
	@echo "Starting FastAPI server..."
	poetry run python -m suggestly.serve_api

# Run tests
test:
	@echo "Running test suite..."
	poetry run pytest tests/ -v --cov=src --cov-report=term-missing
	@echo "✅ Tests completed!"

# Lint code
lint:
	@echo "Running linting checks..."
	poetry run ruff check src/ tests/
	@echo "✅ Linting completed!"

# Format code
format:
	@echo "Formatting code..."
	poetry run black src/ tests/
	@echo "✅ Code formatted!"

# Type checking
type-check:
	@echo "Running type checks..."
	poetry run mypy src/
	@echo "✅ Type checking completed!"

# Clean generated files
clean:
	@echo "Cleaning generated files..."
	rm -rf data/*.csv data/*.json
	rm -rf models/*.pkl models/*.bin models/*.json
	rm -rf artifacts/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	@echo "✅ Cleanup completed!"

# Development setup
dev-setup: install
	@echo "Setting up development environment..."
	poetry run pre-commit install
	@echo "✅ Development environment ready!"

# Full pipeline
pipeline: data train test
	@echo "✅ Full pipeline completed successfully!"

# Quick start (generate data and train)
quick-start: data train
	@echo "✅ Quick start completed! Run 'make serve' to start the API."
