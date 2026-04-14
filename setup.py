"""IDOF-Net: Infinite-Dimensional Operator Flow Network.

A mathematically rigorous, resolution-invariant architecture for zero-shot
lesion localization and severity scoring in medical imaging via operator
flows in Reproducing Kernel Hilbert Spaces and Measure Transport Theory.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="idofnet",
    version="1.0.0",
    author="IDOF-Net Authors",
    description=(
        "Infinite-Dimensional Operator Flow Network for Zero-Shot "
        "Lesion Localization and Severity Scoring"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/idofnet/IDOF-Net",
    packages=find_packages(exclude=["tests*", "scripts*", "notebooks*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "pytest-cov>=4.1.0",
            "flake8>=6.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipywidgets>=8.0.0",
        ],
    },
)
