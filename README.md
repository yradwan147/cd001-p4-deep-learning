# Project 4 — Deep Learning Systems (cd001-p4)

Final-capstone deliverable for Udacity AI Mastery Capstone Project 4.
End-to-end deep-learning workflow on **CIFAR-10**: train three
PyTorch models (MLP, SmallCNN, SmallCNN+Dropout) under identical
optimisation conditions, ablate the architecture choice, and ship
the best checkpoint.

Project 7 (industry synthesis, healthcare) reuses the trained
`SmallCNN.embed()` method as a transferable image-feature extractor
on a separate channel of the breast-cancer triage workflow.

## What's in here

```
deep_learning.ipynb     Executable end-to-end notebook (runs in seconds; it loads the
                        already-trained checkpoints + history JSON instead of re-training)
build_notebook.py       Source of deep_learning.ipynb
models.py               MLP, SmallCNN, SmallCNN+Dropout (importable for Project 7)
train.py                CLI training loop (3 models, 8 epochs, MPS); writes the JSON
                        history files + best_cnn.pt
history_*.json          Loss/accuracy curves per epoch (one JSON per model)
best_cnn.pt             Trained SmallCNN weights (best epoch on test acc)
Report.md               Written analysis with APA citations
requirements.txt
README.md / LICENSE / .gitignore
```

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60K
32×32 RGB images across 10 classes. Downloaded automatically by
`torchvision.datasets.CIFAR10` on first run.

## Methodology

Three models are trained under an identical optimisation recipe so
that the comparison isolates the *architecture* choice:

* **AdamW** (lr = 1e-3, weight_decay = 1e-4)
* **batch size 128**, **8 epochs**
* `RandomCrop(32, padding=4)` + `RandomHorizontalFlip` augmentation
  on the training split (test split untouched)
* CIFAR-10 channel-wise normalisation

The three models:

| Model | Params | Description |
|---|---|---|
| MLP | 1.84 M | Flatten + 2 hidden layers (512 units, ReLU) |
| SmallCNN | 0.13 M | Three conv blocks + global avg pool + linear head |
| SmallCNN+Dropout | 0.13 M | Same as SmallCNN, `Dropout(0.3)` on the classifier head |

## Running

```bash
# Train the three models from scratch (one-off; ~10 min on MPS)
python train.py --epochs 8

# Run the analysis notebook (re-uses the history JSON, ~5 s)
jupyter nbconvert --to notebook --execute --inplace deep_learning.ipynb
```

## License

MIT. CIFAR-10 is hosted by U. of Toronto and is free for academic use.
