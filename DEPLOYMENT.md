# Deployment Guide & QA Checklist

> **Mission Critical**: Ensure successful deployment with zero errors.

---

## 📋 Table of Contents

- [Pre-Deployment Checklist](#-pre-deployment-checklist)
- [Execution Guide](#-execution-guide-kagglecloud)
- [Monitoring & Validation](#-monitoring--validation)
- [Troubleshooting & Recovery](#-troubleshooting--recovery)
- [Performance Tuning](#-performance-tuning)
- [Production Best Practices](#-production-best-practices)

---

## 📋 Pre-Deployment Checklist

### Phase 1: File Verification
- [ ] **Codebase**: Ensure `ENSEMBLE_FINAL_ROBUST.ipynb` or `WORLDSTRAT_ENSEMBLE_CORRECTED.py` is present
- [ ] **Weights**: Verify presence of trained checkpoints:
    - `swin2sr_best.pth` (expected: ~230MB)
    - `realesrgan_best.pth` (expected: ~280MB)
- [ ] **Data**: Confirm `test.csv` exists with required columns:
    - `lr_path`: Path to Sentinel-2 input images
    - `location` (optional): Sample identifier

### Phase 2: Environment Setup
- [ ] **Compute**: GPU (P100 or T4) is strongly recommended
    - Minimum: 8GB VRAM
    - Recommended: 16GB VRAM for batch_size > 1
- [ ] **Internet**: Enabled for installing `transformers` and `timm` libraries
- [ ] **Disk Space**: Ensure at least 2GB free for inputs/outputs
    - Test set (~500MB) + Predictions (~500MB) + Models (~500MB) + Buffer (500MB)

### Phase 3: Dependency Check

Run this verification script:

```python
# verify_env.py
import sys

checks = {
    'Python version': sys.version_info >= (3, 8),
    'PyTorch': False,
    'Transformers': False,
    'Rasterio': False,
    'CUDA': False
}

try:
    import torch
    checks['PyTorch'] = True
    checks['CUDA'] = torch.cuda.is_available()
except: pass

try:
    import transformers
    checks['Transformers'] = True
except: pass

try:
    import rasterio
    checks['Rasterio'] = True
except: pass

for name, status in checks.items():
    print(f"{'✅' if status else '❌'} {name}")
```

**Expected output**: All ✅

---

## 🚀 Execution Guide (Kaggle/Cloud)

### Step 1: Notebook Setup

1.  **Create** a New Notebook on Kaggle
2.  **Configure** Accelerator:
    - Navigate to: `Settings → Accelerator`
    - Select: **GPU P100** or **GPU T4 x2**
    - For multi-GPU: T4 x2 provides 1.7x speedup
3.  **Persistence**: Set to "Files only" or "No persistence"
    - Reduces I/O overhead
    - Prevents checkpoint accumulation

### Step 2: Data Input

Add datasets via the "Add Input" sidebar:

*   **Training Output**: Your notebook containing `.pth` files
    - Path: `/kaggle/input/your-training-notebook/`
    - Must contain: `swin2sr_best.pth`, `realesrgan_best.pth`
    
*   **WorldStrat Dataset**: Test split and images
    - Path: `/kaggle/input/worldstrat/`
    - Must contain: `test.csv`, `test/` (image directory)

### Step 3: Execute Cells

Run cells in order and **monitor specific checkpoints**:

#### Cell 1-2: Environment Setup (30 seconds)
```
✅ Dependencies installed
✅ GPU detected: Tesla T4 (15GB)
```

#### Cell 3: Checkpoint Detection (5 seconds)
```
✅ swin2sr    | /kaggle/input/training/swin2sr_best.pth
✅ realesrgan | /kaggle/input/weights/realesrgan_best.pth
MODELS AVAILABLE: 2/2
```

**If failed**: Update paths in `MODEL_CONFIGS` dictionary

#### Cell 4-5: Dataset & Architecture (instant)
```
✅ Dataset class defined
✅ Real-ESRGAN RRDBNet architecture defined
```

#### Cell 6: Model Loading ⚠️ CRITICAL
```
Loading: SWIN2SR
  → Creating HuggingFace Swin2SR architecture...
  → Loading YOUR weights: /path/to/swin2sr_best.pth
  ✅ All weights loaded perfectly!
  → Testing inference...
  ✅ Test passed: (1,3,64,64) → (1,3,256,256)

Loading: REAL-ESRGAN
  → Creating RRDBNet architecture...
  → Loading YOUR weights: /path/to/realesrgan_best.pth
  ✅ All weights loaded perfectly!
  ✅ Test passed: (1,3,64,64) → (1,3,256,256)
```

**Critical**: Both models must show ✅. If ANY model fails:
- STOP and check error message
- Verify architecture matches training (depths, embed_dim)
- See [Troubleshooting](#troubleshooting--recovery)

#### Cell 7: Validation PSNR (2-5 minutes)
```
VALIDATION PSNR COMPUTATION
  swin2sr:    ████████████████████ 100%
  realesrgan: ████████████████████ 100%

VALIDATION PSNR RANKING
🥇 1. swin2sr     | 29.583 dB
🥈 2. realesrgan  | 29.124 dB
```

**Expected**: 28.8-30.0 dB range

#### Cell 8-9: Ensemble Weighting & Validation (3-5 minutes)
```
ENSEMBLE WEIGHT COMPUTATION
  Strategy: SOFTMAX (T=2.0)
  Weights: [0.6532, 0.3468]

ENSEMBLE VALIDATION RESULTS
  Swin2SR:     29.583 dB
  Real-ESRGAN: 29.124 dB
  Ensemble:    29.834 dB  (+0.251 dB improvement)
  ✅ EXCELLENT: Ensemble improves over best single model
```

**Expected**: +0.2 to +0.4 dB improvement

#### Cell 10: Test Inference (12-20 minutes)
```
TEST SET INFERENCE
  Test samples: 149
  Mode: Ensemble (2 models)

Test Inference:  48%|████████          | 71/149 [06:42<07:23, 0.18 it/s]
```

**Monitor**:
- Progress bar updates every ~20 seconds
- No error messages in output
- GPU utilization ~85-95% (`nvidia-smi`)

**If frozen > 20 min**: See [Troubleshooting](#-troubleshooting--recovery)

#### Cell 11: Save Config (1 second)
```
🎉 ENSEMBLE INFERENCE PIPELINE COMPLETE!
  Models: 2 (swin2sr, realesrgan)
  Strategy: softmax
  Ensemble PSNR: 29.83 dB
```

### Step 4: Verify Outputs

```bash
# Check prediction folder
ls -lh /kaggle/working/predictions/

# Should show:
# -rw-r--r-- 1 user user 3.2M Feb  4 12:30 location_001.tif
# -rw-r--r-- 1 user user 3.5M Feb  4 12:30 location_002.tif
# ...
# (149 files, ~3-5 MB each)
```

**Validation checks**:
- [ ] File count matches test set size (149 files)
- [ ] Each file 3-5 MB (512×512×3 uint16)
- [ ] No 0-byte or corrupt files
- [ ] Total size ~500-700 MB

---

## 📊 Monitoring & Validation

### Real-Time Monitoring

#### GPU Usage
```bash
# In separate terminal (if local) or new notebook cell
!watch -n 1 nvidia-smi
```

**Expected**:
- GPU Utilization: 85-95%
- Memory Usage: 11-13 GB / 15 GB
- Temperature: <80°C

#### Process Monitoring
```bash
# Check if Python process running
!ps aux | grep python

# Monitor disk I/O
!iostat -x 1
```

### Post-Execution Validation

#### Output Quality Check
```python
import rasterio
import numpy as np

# Load a prediction
with rasterio.open('/kaggle/working/predictions/location_001.tif') as src:
    img = src.read()
    
    print(f"Shape: {img.shape}")        # Expected: (3, 512, 512)
    print(f"Dtype: {img.dtype}")        # Expected: uint16
    print(f"Range: [{img.min()}, {img.max()}]")  # Expected: [0, 4095]
    print(f"Mean: {img.mean():.1f}")    # Expected: 800-2000
```

#### Sanity PSNR Check (if ground truth available)
```python
from skimage.metrics import peak_signal_noise_ratio as psnr

lr_img = load_sentinel2('location_001.tif')
sr_img = load_prediction('location_001.tif')
hr_img = load_worldview('location_001.tif')

print(f"PSNR (LR vs HR): {psnr(lr_img, hr_img, data_range=4095):.2f} dB")
print(f"PSNR (SR vs HR): {psnr(sr_img, hr_img, data_range=4095):.2f} dB")
```

**Expected**: SR PSNR > LR PSNR (improvement of +8 to +12 dB)

---

## 🚨 Troubleshooting & Recovery

### Common Errors

#### 1. "Checkpoints not found"
**Cause**: Path mismatch or files not added to input  
**Fix**:
```python
# Debug: List all .pth files
!find /kaggle/input -name "*.pth"

# Update MODEL_CONFIGS in Cell 3
MODEL_CONFIGS = {
    'swin2sr': {
        'checkpoints': ['/kaggle/input/ACTUAL_PATH/swin2sr_best.pth']
    }
}
```

#### 2. "CUDA Out of Memory"
**Cause**: Batch size too large or previous process holding memory  
**Fix**:
```python
# Step 1: Clear cache
import torch, gc
torch.cuda.empty_cache()
gc.collect()

# Step 2: Restart kernel
# Kernel → Restart & Clear Output

# Step 3: Reduce batch size (if modified from default)
BATCH_SIZE = 1  # Most conservative
```

**Persistent OOM**:
```bash
# Check for zombie processes
!nvidia-smi

# Kill if needed (replace PID)
!kill -9 <PID>
```

#### 3. "Architecture mismatch"
**Cause**: Checkpoint saved with different model config  
**Fix**:
```python
# Inspect checkpoint structure
checkpoint = torch.load('/path/to/swin2sr_best.pth', map_location='cpu')
print("Keys:", checkpoint.keys())

# If 'model_state' key:
state_dict = checkpoint['model_state']

# If 'state_dict' key:
state_dict = checkpoint['state_dict']

# Check if weights are for correct architecture
print("First layer shape:", next(iter(state_dict.values())).shape)
```

#### 4. "Git Push Failed (HTTP 408 / RPC failed)"
**Cause**: Pushing large files (weights) over HTTP  
**Fix**:
```bash
# Option 1: Undo commit and exclude weights
git reset --soft HEAD~1
git reset HEAD final-models/*.pth
git commit -m "Update code (weights excluded)"
git push

# Option 2: Use Git LFS (recommended)
git lfs install
git lfs track "*.pth"
git add .gitattributes
git commit -m "Add Git LFS tracking"
git push
```

#### 5. "Inference hanging"
**Symptoms**: Progress bar frozen > 20 minutes  
**Diagnosis**:
```python
# Check if process still alive
!ps aux | grep python | grep -v grep

# Check GPU activity
!nvidia-smi dmon -c 1
```

**Fix**:
1. Wait 5 more minutes (might be slow batch)
2. If still frozen: `Kernel → Interrupt`
3. Resume from checkpoint (if implemented) or restart

---

## ⚡ Performance Tuning

### Optimal Configurations by Hardware

| GPU | batch_size | num_workers | Expected Time (149 imgs) |
|-----|------------|-------------|--------------------------|
| 2x T4 | 8 | 4 | ~8 minutes |
| 1x T4 | 4 | 2 | ~12 minutes |
| 1x P100 | 4 | 2 | ~14 minutes |
| CPU | 1 | 0 | ~180 minutes ⚠️ |

### Advanced Optimizations

#### 1. Mixed Precision (FP16)
```python
# Add to Cell 2
from torch.cuda.amp import autocast

# Modify inference loop in Cell 10
with autocast():
    sr = model(lr)

# Expected: 1.3-1.5x faster, same accuracy
```

#### 2. TorchScript Compilation
```python
# After model loading
model = torch.jit.script(model)
model = torch.jit.optimize_for_inference(model)

# Expected: 1.1-1.2x faster
```

#### 3. Prefetching
```python
# Modify DataLoader in Cell 7
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    num_workers=4,  # Increase from 2
    pin_memory=True,
    prefetch_factor=2  # Prefetch 2 batches
)

# Expected: 10-15% faster
```

---

## 🏭 Production Best Practices

### 1. Backup & Recovery

#### Before Deployment
```bash
# Backup original checkpoints
cp final-models/swin2sr_best.pth final-models/swin2sr_best.pth.backup
cp final-models/realesrgan_best.pth final-models/realesrgan_best.pth.backup

# Version outputs
OUTPUT_DIR="/output/predictions_v1.0_$(date +%Y%m%d_%H%M%S)"
```

#### Checkpoint-based Processing
```python
# Save progress every 50 images
checkpoint_file = 'processing_checkpoint.json'

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, 'r') as f:
        start_idx = json.load(f)['last_processed']
else:
    start_idx = 0

for idx in range(start_idx, len(test_df)):
    # Process image...
    
    if (idx + 1) % 50 == 0:
        with open(checkpoint_file, 'w') as f:
            json.dump({'last_processed': idx + 1}, f)
```

### 2. Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('inference.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Use in inference loop
logger.info(f"Processing {location}: PSNR = {psnr:.2f} dB")
logger.warning(f"Low PSNR detected: {psnr:.2f} dB for {location}")
logger.error(f"Failed to process {location}: {error}")
```

### 3. Quality Gates

```python
# After inference, run quality checks
def validate_output(pred_dir, min_psnr=28.0):
    failed = []
    
    for file in pred_dir.glob('*.tif'):
        with rasterio.open(file) as src:
            img = src.read()
            
            # Check 1: Shape
            if img.shape != (3, 512, 512):
                failed.append((file, "Invalid shape"))
                continue
            
            # Check 2: Range
            if img.max() < 100 or img.min() < 0:
                failed.append((file, "Suspicious pixel values"))
            
            # Check 3: PSNR (if ground truth available)
            if psnr < min_psnr:
                failed.append((file, f"Low PSNR: {psnr:.2f}"))
    
    return failed

# Run validation
failed_files = validate_output(Path('/kaggle/working/predictions'))
if failed_files:
    logger.warning(f"Found {len(failed_files)} suspicious outputs")
```

---

## ✅ Success Criteria

### Minimum (Job Safe)
- ✅ Both models loaded (Cell 6)
- ✅ Test predictions generated (Cell 10)
- ✅ Files downloadable and openable
- ✅ Submission accepted by competition
- ✅ Score > 28.0 dB (reasonable baseline)

### Target (Good Job)
- ✅ Both models loaded perfectly
- ✅ Validation PSNRs: 29.3-29.8 dB (Swin2SR), 28.8-29.2 (ESRGAN)
- ✅ Ensemble improves: +0.2-0.4 dB
- ✅ All test predictions generated (0 failures)
- ✅ Submission score: 29.5-29.8 dB
- ✅ Rank: Top 50%

### Excellence (Promotion Worthy)
- ✅ Perfect execution (0 warnings, 0 errors)
- ✅ Ensemble improvement: +0.3+ dB
- ✅ Test score: ≥ 30.0 dB
- ✅ Rank: Top 30%
- ✅ Can confidently explain all decisions

---

<div align="center">
  
**Good luck with deployment!** 🚀

*Built with production-grade reliability*

</div>
