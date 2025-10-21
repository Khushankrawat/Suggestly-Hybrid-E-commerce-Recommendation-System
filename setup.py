#!/usr/bin/env python3
"""Setup script for Suggestly recommendation system."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Setup Suggestly recommendation system."""
    print("🚀 Setting up Suggestly Recommendation System")
    print("=" * 50)
    
    # Check if Poetry is installed
    try:
        subprocess.run(["poetry", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Poetry not found. Please install Poetry first:")
        print("   curl -sSL https://install.python-poetry.org | python3 -")
        sys.exit(1)
    
    # Install dependencies
    if not run_command("poetry install", "Installing dependencies"):
        sys.exit(1)
    
    # Generate sample data
    if not run_command("poetry run python -m suggestly.data_prep", "Generating sample data"):
        sys.exit(1)
    
    # Train models
    if not run_command("poetry run python -m suggestly.recommend", "Training models"):
        sys.exit(1)
    
    # Run tests
    if not run_command("poetry run pytest tests/ -v", "Running tests"):
        print("⚠️  Tests failed, but continuing...")
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("   • Run demo: python example.py")
    print("   • Start API: make serve")
    print("   • Use CLI: poetry run python -m suggestly.cli recommend 0")
    print("   • Check notebooks: jupyter notebook notebooks/")


if __name__ == "__main__":
    main()
