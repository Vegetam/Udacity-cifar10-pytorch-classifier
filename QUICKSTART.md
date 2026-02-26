# ⚡ Quick Start

Get up and running in under 5 minutes.

## 1. Clone & Install

```bash
git clone https://github.com/yourusername/cifar10-pytorch-classifier.git
cd cifar10-pytorch-classifier
pip install -r requirements.txt
```

## 2. Run the Notebook (Recommended)

```bash
jupyter notebook notebooks/image_classification.ipynb
```
Run all cells top-to-bottom. CIFAR-10 downloads automatically (~170 MB).

## 3. Run the Pipeline Script

```bash
python run.py
```

Customize with flags:
```bash
python run.py --epochs 30 --batch-size 128 --lr 0.0005
```

## 4. Run Tests

```bash
pytest tests/ -v
```

## Expected Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~70–75% |
| Minimum Required | 45% |
| Training Time (CPU) | ~20–30 min |
| Training Time (GPU) | ~3–5 min |
