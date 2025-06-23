from setuptools import setup, find_packages
import os

# Read the README.md file from the lms-core-ai directory
readme_path = os.path.join(os.path.dirname(__file__), "README.md")
with open(readme_path, "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ss-lms-core",
    version="0.1.0",
    packages=find_packages(),
    package_dir={"": "."},  # This tells setuptools that packages are in the current directory
    install_requires=[
        "pandas",
        "matplotlib",
        "seaborn",
        "wordcloud",
        "numpy",
        "scikit-learn",
        "tensorflow",
        "fastapi",
        "uvicorn"
    ],
    extras_require={
        "dev": [
            "pytest",
            "black",
            "flake8",
            "mypy",
        ],
    },
    author="Shiksha Sutram Team",
    author_email="your.email@example.com",
    description="Core package for Shiksha Sutram Learning Management System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/shiksha-sutram-lms",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Education",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    # Add entry points if you have any command-line tools
    entry_points={
        "console_scripts": [
            # "ss-lms=ss.lms.core.cli:main",  # Uncomment if you add CLI tools
            # "student-eda=ss.lms.core.eda.student_profile_eda:main", Uncomment if eda add to core
            "student-eda=notebooks.student_profile_eda:main", #run eda
            "train-ml=scripts.main:main",  # To model training
        ],
    },
) 