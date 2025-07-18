#!/usr/bin/env python3

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    requirements = requirements_path.read_text().strip().split('\n')
    requirements = [req.strip() for req in requirements if req.strip() and not req.startswith('#')]
else:
    requirements = [
        "python-dotenv>=0.19.0",
        "opencv-python>=4.5.0",
        "numpy>=1.21.0",
        "torch>=1.9.0",
        "transformers>=4.20.0",
        "pillow>=8.3.0",
        "boto3>=1.20.0",
        "psycopg2-binary>=2.9.0",
        "qdrant-client>=1.0.0",
    ]

setup(
    name="oriane-extraction-sdk",
    version="1.0.0",
    author="Alex Colls",
    author_email="alex@oriane.xyz",
    description="GPU-accelerated video processing SDK for frame extraction, deduplication, and embedding inference",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/OrianeExtractionSDK-python",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "flake8>=4.0.0",
            "black>=22.0.0",
            "mypy>=0.910",
            "pre-commit>=2.15.0",
        ],
        "test": [
            "pytest>=6.0.0",
            "pytest-cov>=3.0.0",
            "pytest-mock>=3.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "oriane-sdk=oriane_extraction_sdk.cli:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
