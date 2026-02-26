from setuptools import setup, find_packages

setup(
    name="cifar10-pytorch-classifier",
    version="1.0.0",
    description="CIFAR-10 image classification with PyTorch — Udacity Deep Learning Project",
    author="Your Name",
    python_requires=">=3.8",
    packages=find_packages(where=".", include=["src", "src.*"]),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "matplotlib>=3.7.0",
        "numpy>=1.24.0",
        "Pillow>=9.5.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "flake8>=6.0.0",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
