from setuptools import setup, find_packages

setup(
    name="dataflow",
    version="1.0.0",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "dataflow=dataflow.cli:main",
        ],
    },
    python_requires=">=3.9",
)
