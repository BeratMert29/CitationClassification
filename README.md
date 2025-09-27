# Citation Intent Classification

A BERT-based Turkish citation intent classifier that categorizes academic citations into 6 classes: background, basis, support, other, discuss, and differ.

## Features

- **BERTurk Model**: Uses `dbmdz/bert-base-turkish-cased` for Turkish text understanding
- **Focal Loss**: Handles class imbalance with weighted focal loss
- **Data Augmentation**: Contextual word substitution for minority classes
- **Visual Analysis**: Confusion matrix plots for model evaluation
- **Cross-Platform**: Works on Windows, macOS, and Linux

## Installation

### Prerequisites

- Python 3.11
- Conda or Miniconda

### Step 1: Create Environment

```bash
conda env create -f environment.yml
conda activate myenv
```

### Step 2: Install Dependencies (OS/Hardware specific)

Pick ONE method (pip or conda) based on your setup.

**pip (recommended if you already use pip/venv):**

- Windows/Linux with NVIDIA GPU (CUDA 11.8):
```bash
pip install -r requirements.txt
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

- Windows/Linux CPU only:
```bash
pip install -r requirements.txt
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

- macOS:
```bash
pip install torch==2.7.1
```

**conda (official PyTorch channel):**
```bash
# Windows/Linux with NVIDIA GPU
conda install pytorch==2.7.1 pytorch-cuda=11.8 -c pytorch -c nvidia 
# or CPU-only
conda install pytorch==2.7.1 cpuonly -c pytorch
```

**macOS (conda):**
```bash
conda install pytorch==2.7.1 -c pytorch  # Uses MPS (Apple Metal) when available
```

## Usage

### Training

```bash
python trainingModel.py
```

### Data Requirements

- CSV file with columns: `citation_context`, `citation_intent`
- Expected labels: `["background", "basis", "support", "other", "discuss", "differ"]`

### Output

- **Model**: Saved to `models/berturk_intent_best/`
- **Checkpoint**: `models/best_model.pt`
- **Visualizations**: `reports/confusion_matrix_test.png` and `reports/confusion_matrix_test_norm.png`


## Model Architecture

- **Base Model**: BERTurk (Turkish BERT)
- **Classification Head**: 6-class classifier
- **Loss Function**: Focal Loss with class weights
- **Optimizer**: AdamW with linear warmup scheduler
- **Data Split**: 80% train, 20% test

## Data Augmentation

- **Method**: Contextual word substitution using Turkish BERT
- **Target**: Minority classes (support, differ)
- **Protection**: Preserves special `<CITE>` tokens

## Performance Monitoring

- Training loss and accuracy per epoch
- Test loss and accuracy
- Confusion matrix visualizations (counts and normalized)

## File Structure

```
├── trainingModel.py          # Main training script
├── environment.yml           # Conda environment
├── requirements.txt          # Python dependencies
├── cec_citation_single_cite_202509170922.csv  # Dataset
├── models/                   # Saved models
│   ├── best_model.pt
│   └── berturk_intent_best/
├── Kemal-inAskerleri/CleaningDataScripts #SQL Data cleaning
    ├── main.py
    └── test_regex.py
└── reports/                  # Visualizations
    ├── confusion_matrix_test.png
    └── confusion_matrix_test_norm.png
```

## Troubleshooting

### CUDA Issues
- Ensure NVIDIA drivers are up to date
- Verify CUDA compatibility with PyTorch version
- Use CPU version if GPU unavailable

### Memory Issues
- Reduce `batch_size` in DataLoader
- Decrease `max_length` in tokenizer
- Use gradient accumulation for larger effective batch sizes

### Dependencies
- All packages except PyTorch are cross-platform
- Install PyTorch separately based on your OS and hardware