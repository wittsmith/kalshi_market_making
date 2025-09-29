#!/usr/bin/env python3
"""
Setup script for Prediction Market Market-Making Algorithm

This script provides installation and setup functionality for the project,
including dependency management, configuration setup, and testing.
"""

from setuptools import setup, find_packages
import os
import sys
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

# Read requirements
def read_requirements():
    with open('requirements.txt', 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

# Read version
def get_version():
    with open('src/mm/__init__.py', 'r') as f:
        for line in f:
            if line.startswith('__version__'):
                return line.split('=')[1].strip().strip('"').strip("'")
    return '1.0.0'

setup(
    name="prediction-market-maker",
    version=get_version(),
    author="Your Name",
    author_email="your.email@example.com",
    description="Advanced market-making algorithm for prediction markets with binary outcomes",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/prediction-market-maker",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/prediction-market-maker/issues",
        "Documentation": "https://github.com/yourusername/prediction-market-maker/blob/main/README.md",
        "Source Code": "https://github.com/yourusername/prediction-market-maker",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "isort>=5.12.0",
            "pre-commit>=3.3.0",
        ],
        "ml": [
            "tensorflow>=2.13.0",
            "xgboost>=1.7.0",
            "lightgbm>=4.0.0",
            "scikit-learn>=1.3.0",
        ],
        "viz": [
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
            "plotly>=5.15.0",
            "bokeh>=3.2.0",
        ],
        "quant": [
            "quantlib>=1.31",
            "pyfolio>=0.9.2",
            "empyrical>=0.5.5",
            "cvxpy>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "market-maker=mm.improved_quote:main",
            "backtest=improved_backtest:main",
            "analyze=performance_analysis:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config/*.yaml", "data/*.parquet", "*.md"],
    },
    zip_safe=False,
    keywords=[
        "market-making",
        "prediction-markets",
        "algorithmic-trading",
        "quantitative-finance",
        "risk-management",
        "binary-options",
        "kalshi",
        "polymarket",
    ],
)

