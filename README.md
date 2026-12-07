# PMD-scHiC: Population Moment Distillation with Cell-Specific Tangent Decomposition for Single-Cell Hi-C Enhancement

PMD-scHiC enhances sparse single-cell Hi-C maps using a two-stage teacher–student framework. A frozen bulk Hi-C teacher guides the population-shared component, while an independent residual branch preserves cell-specific differences. Inference requires only the student model and a single-cell input.

## Architecture

![PMD-scHiC architecture](assets/architecture.png)

## Environment setup

Use Linux, Python 3.10, and an NVIDIA GPU with a driver compatible with CUDA 11.7. Run these commands from the repository root:

```bash
conda create -n pmd-schic python=3.10 -y
conda activate pmd-schic
python -m pip install --upgrade pip
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

Check GPU availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Project structure

```text
.
├── README.md
├── requirements.txt
├── assets/
│   └── architecture.png          # Method overview from the paper
├── configs/
│   ├── teacher.yaml              # Teacher training settings
│   └── student.yaml              # Student training settings
├── scripts/
│   ├── prepare_data.py           # Prepare inputs from existing processed data
│   ├── train_teacher.py          # Stage I: bulk teacher training
│   ├── train_student.py          # Stage II: student training for one fold
│   └── predict.py                # Predict held-out cells for one fold
├── src/
│   ├── teacher.py                # Bulk teacher architecture
│   ├── student.py                # Shared and cell-specific branches
│   ├── layers.py                 # Common neural network layers
│   ├── data.py                   # Data loading, patches, and cell cohorts
│   ├── losses.py                 # Training loss functions
│   ├── teacher_training.py       # Teacher optimization
│   ├── student_training.py       # Student optimization and distillation
│   ├── inference.py              # Patch prediction and reconstruction
│   ├── configuration.py          # Configuration loading and validation
│   ├── training_utils.py         # Device, random seed, and checkpoint helpers
│   └── paths.py                  # Relative path handling
└── results/
    ├── teacher/
    │   └── teacher_best.pt        # Shared teacher checkpoint
    └── students/
        └── fold_0 … fold_4/
            └── training/
                └── student_best.pt  # Student checkpoint for each fold
```
