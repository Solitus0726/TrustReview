from setuptools import setup, find_packages

setup(
    name="DoveScore",
    version="0.1.0",
    description="A modular evaluator for information alignment",
    author="Danna Zheng",
    packages=find_packages(),  
    install_requires=[
        "openai>=1.79.0",
        "pydantic>=2.11.4",
        "datasets>=3.6.0"
    ],
    python_requires=">=3.9.21",
)