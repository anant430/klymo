# 🛰️ WorldStrat Super-Resolution Training Documentation

## Multi-GPU Configuration for Kaggle 2×T4

**Date:** Updated for 2×T4 (30GB total VRAM)  
**Platform:** Kaggle Notebooks  
**Accelerator:** 2× NVIDIA T4 (15GB each)

---

## 📊 Model Configuration Summary

| Model | Notebook | Batch Size | Per GPU | Effective | Epochs | Est. Time |
|-------|----------|------------|---------|-----------|--------|-----------|
| **Swin2SR** | `model-swin2sr.ipynb` | 16 | 8 | 32 | 100 | ~13 hours |
| **HAT-M** | `model-hatm.ipynb` | 24 | 12 | 48 | 120 | ~9 hours |
| **HAT-L** | `model-hatl.ipynb` | 16 | 8 | 32 | 120 | ~12 hours |
| **HAT-S** | `model-hats.ipynb` | 32 | 16 | 64 | 120 | ~6 hours |
| **Real-ESRGAN** | `model-enrgan.ipynb` | 24 | 12 | 48 | 80 | ~6 hours |

> **Note:** Effective batch size = `batch_size × gradient_accumulation_steps (2)`

---

## 🔧 Changes Made

### 1. Multi-GPU Support (DataParallel)

All notebooks now support 2×T4 multi-GPU training:

```python
# Cell 5: Model Loading
if torch.cuda.device_count() >= 2:
    model = nn.DataParallel(model, device_ids=[0, 1])
    multi_gpu = True

# For optimizer/saving - extract base model
base_model = model.module if multi_gpu else model
optimizer = optim.AdamW(base_model.parameters(), lr=2e-4)
```

### 2. Gradient Accumulation

All models use 2-step gradient accumulation to increase effective batch size:

```python
gradient_accumulation_steps = 2

for batch_idx, (lr_imgs, hr_imgs) in enumerate(train_loader):
    with autocast():
        loss = criterion(model(lr_imgs), hr_imgs)
        loss = loss / gradient_accumulation_steps
    
    scaler.scale(loss).backward()
    
    if (batch_idx + 1) % gradient_accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

### 3. DataLoader Optimizations

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,  # Model-specific
    shuffle=True,
    num_workers=4,          # 2 per GPU
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=True,
    drop_last=True
)
```

---

## 🐛 Preprocessing Bug Fixes

### Problem: Non-contiguous Memory Error
**Cause:** NumPy flip/rotate operations return views, not copies  
**Fix:** Use `np.ascontiguousarray()` after augmentation

```python
# After augmentation
lr_patch = np.ascontiguousarray(lr_patch)
hr_patch = np.ascontiguousarray(hr_patch)
```

### Problem: Variable Validation Sizes
**Cause:** Random crops in validation caused batch collation errors  
**Fix:** Center crop for validation

```python
def random_crop(self, lr_img, hr_img):
    if self.train:
        # Random crop for training
        lr_y = random.randint(0, max_y)
        lr_x = random.randint(0, max_x)
    else:
        # CENTER crop for validation - consistent sizes
        lr_y = max_y // 2
        lr_x = max_x // 2
```

### Problem: Inconsistent Normalization
**Cause:** Data sometimes pre-normalized (0-1), sometimes raw uint16  
**Fix:** Adaptive normalization detection

```python
def normalize_sentinel(self, img):
    img = img.astype(np.float32)
    if img.max() <= 2.0:  # Already normalized
        return np.clip(img, 0.0, 1.0)
    else:  # Raw uint16 data
        return np.clip(img / 3000.0, 0.0, 1.0)
```

### Problem: Small Images
**Cause:** Some images smaller than patch_size caused cropping failures  
**Fix:** Reflect padding before cropping

```python
def load_and_process_lr(self, lr_path):
    lr_img = tiff.imread(lr_path)
    # Pad if smaller than patch size
    if lr_img.shape[0] < self.patch_size or lr_img.shape[1] < self.patch_size:
        pad_h = max(0, self.patch_size - lr_img.shape[0])
        pad_w = max(0, self.patch_size - lr_img.shape[1])
        lr_img = np.pad(lr_img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    return lr_img
```

### Problem: Shape Mismatches
**Cause:** Edge cases where patches had wrong dimensions  
**Fix:** Assert shapes before tensor conversion

```python
assert lr_patch.shape == (self.patch_size, self.patch_size, 3), \
    f"LR patch shape mismatch: {lr_patch.shape}"
assert hr_patch.shape == (self.hr_patch_size, self.hr_patch_size, 3), \
    f"HR patch shape mismatch: {hr_patch.shape}"
```

### Problem: NaN values
**Cause:** Invalid sensor readings or corrupted data  
**Fix:** NaN replacement + final clamp

```python
lr_tensor = torch.clamp(torch.nan_to_num(lr_tensor, 0.0), 0.0, 1.0)
hr_tensor = torch.clamp(torch.nan_to_num(hr_tensor, 0.0), 0.0, 1.0)
```

---

## 📁 Notebook Cell Structure

All notebooks follow this consistent structure:

| Cell | Purpose |
|------|---------|
| **Cell 0** | Dependencies + Pretrained Weights Download |
| **Cell 1** | Imports (torch, nn, tqdm, tifffile, etc.) |
| **Cell 1.5** | Dataset Caching (parallel loading into RAM) |
| **Cell 2** | `WorldStratDataset` class (FIXED VERSION) |
| **Cell 3** | DataLoader creation (2×T4 optimized) |
| **Cell 4** | Preprocessing validation (assertions) |
| **Cell 5** | Model loading + DataParallel wrapping |
| **Cell 6A** | WinnerLoss function (Charbonnier + LPIPS + Wavelet + MS-SSIM) |
| **Cell 6B** | Monitoring setup (`log_checkpoint` function) |
| **Cell 6C** | Training loop (gradient accumulation, tqdm, checkpoints) |
| **Cell 7** | Training status check (dual GPU memory, ETA) |
| **Cell 8** | Model export (ONNX or state_dict) |

---

## 🎯 WorldStratDataset Class (FIXED VERSION)

```python
class WorldStratDataset(Dataset):
    def __init__(self, df, cache=None, patch_size=192, scale=4, train=True):
        self.df = df.reset_index(drop=True)
        self.cache = cache
        self.patch_size = patch_size
        self.hr_patch_size = patch_size * scale
        self.scale = scale
        self.train = train
    
    def normalize_sentinel(self, img):
        """Adaptive normalization - handles pre-normalized or raw data"""
        img = img.astype(np.float32)
        if img.max() <= 2.0:  # Already normalized
            return np.clip(img, 0.0, 1.0)
        else:  # Raw uint16
            return np.clip(img / 3000.0, 0.0, 1.0)
    
    def normalize_worldview(self, img):
        """Adaptive normalization for HR images"""
        img = img.astype(np.float32)
        if img.max() <= 2.0:  # Already normalized
            return np.clip(img, 0.0, 1.0)
        else:  # Raw uint16
            return np.clip(img / 2000.0, 0.0, 1.0)
    
    def load_and_process_lr(self, lr_path):
        """Load LR with padding for small images"""
        lr_img = tiff.imread(lr_path)
        if lr_img.shape[0] < self.patch_size or lr_img.shape[1] < self.patch_size:
            pad_h = max(0, self.patch_size - lr_img.shape[0])
            pad_w = max(0, self.patch_size - lr_img.shape[1])
            lr_img = np.pad(lr_img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        return lr_img
    
    def load_and_process_hr(self, hr_path):
        """Load HR with padding for small images"""
        hr_img = tiff.imread(hr_path)
        if hr_img.shape[0] < self.hr_patch_size or hr_img.shape[1] < self.hr_patch_size:
            pad_h = max(0, self.hr_patch_size - hr_img.shape[0])
            pad_w = max(0, self.hr_patch_size - hr_img.shape[1])
            hr_img = np.pad(hr_img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        return hr_img
    
    def random_crop(self, lr_img, hr_img):
        """Random crop for training, center crop for validation"""
        max_y = lr_img.shape[0] - self.patch_size
        max_x = lr_img.shape[1] - self.patch_size
        
        if self.train:
            lr_y = random.randint(0, max(0, max_y))
            lr_x = random.randint(0, max(0, max_x))
        else:
            # CENTER CROP for validation
            lr_y = max(0, max_y // 2)
            lr_x = max(0, max_x // 2)
        
        hr_y, hr_x = lr_y * self.scale, lr_x * self.scale
        
        lr_patch = lr_img[lr_y:lr_y+self.patch_size, lr_x:lr_x+self.patch_size]
        hr_patch = hr_img[hr_y:hr_y+self.hr_patch_size, hr_x:hr_x+self.hr_patch_size]
        
        return lr_patch, hr_patch
    
    def augment(self, lr_patch, hr_patch):
        """Data augmentation with contiguous memory fix"""
        # Random horizontal flip
        if random.random() > 0.5:
            lr_patch = np.flip(lr_patch, axis=1)
            hr_patch = np.flip(hr_patch, axis=1)
        
        # Random vertical flip
        if random.random() > 0.5:
            lr_patch = np.flip(lr_patch, axis=0)
            hr_patch = np.flip(hr_patch, axis=0)
        
        # Random 90° rotation
        k = random.randint(0, 3)
        if k > 0:
            lr_patch = np.rot90(lr_patch, k)
            hr_patch = np.rot90(hr_patch, k)
        
        # FIX: Ensure contiguous memory after flip/rotate
        lr_patch = np.ascontiguousarray(lr_patch)
        hr_patch = np.ascontiguousarray(hr_patch)
        
        return lr_patch, hr_patch
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load from cache or disk
        if self.cache:
            lr_img, hr_img = self.cache[idx]
        else:
            lr_img = self.load_and_process_lr(row['lr_path'])
            hr_img = self.load_and_process_hr(row['hr_path'])
        
        # Normalize
        lr_img = self.normalize_sentinel(lr_img)
        hr_img = self.normalize_worldview(hr_img)
        
        # Crop
        lr_patch, hr_patch = self.random_crop(lr_img, hr_img)
        
        # Augment (training only)
        if self.train:
            lr_patch, hr_patch = self.augment(lr_patch, hr_patch)
        
        # Shape verification
        assert lr_patch.shape == (self.patch_size, self.patch_size, 3)
        assert hr_patch.shape == (self.hr_patch_size, self.hr_patch_size, 3)
        
        # To tensor with contiguous memory
        lr_tensor = torch.from_numpy(np.ascontiguousarray(lr_patch.transpose(2, 0, 1))).float()
        hr_tensor = torch.from_numpy(np.ascontiguousarray(hr_patch.transpose(2, 0, 1))).float()
        
        # NaN safety + clamp
        lr_tensor = torch.clamp(torch.nan_to_num(lr_tensor, 0.0), 0.0, 1.0)
        hr_tensor = torch.clamp(torch.nan_to_num(hr_tensor, 0.0), 0.0, 1.0)
        
        return lr_tensor, hr_tensor
```

---

## 🔄 Checkpoint & Resume System

All notebooks support checkpoint resumption:

```python
checkpoint_path = f'/kaggle/working/{MODEL_NAME}_latest.pth'
if os.path.exists(checkpoint_path):
    ckpt = torch.load(checkpoint_path)
    base_model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    scaler.load_state_dict(ckpt['scaler_state'])
    start_epoch = ckpt['epoch'] + 1
    best_psnr = ckpt['best_psnr']
```

Checkpoints saved after each epoch:

```python
torch.save({
    'epoch': epoch,
    'model_state': base_model.state_dict(),  # base_model, not model
    'optimizer_state': optimizer.state_dict(),
    'scheduler_state': scheduler.state_dict(),
    'scaler_state': scaler.state_dict(),
    'best_psnr': best_psnr
}, f'/kaggle/working/{MODEL_NAME}_latest.pth')
```

---

## 📈 Monitoring & Logging

Each notebook logs training progress to JSON:

```python
def log_checkpoint(epoch, psnr, loss, hours, gpu_mb=None):
    checkpoint = {
        'epoch': epoch,
        'psnr': float(psnr),
        'loss': float(loss),
        'hours': float(hours),
        'timestamp': datetime.now().isoformat(),
        'gpu_mb': gpu_mb
    }
    monitor_log['checkpoints'].append(checkpoint)
    
    with open(f'/kaggle/working/{MODEL_NAME}_log.json', 'w') as f:
        json.dump(monitor_log, f, indent=2)
```

---

## ✅ Verification Checklist

Before running each notebook on Kaggle:

- [ ] Accelerator set to **GPU T4 x2**
- [ ] Dataset mounted at `/kaggle/input/dataset/`
- [ ] Pretrained weights available (HAT models need Kaggle dataset)
- [ ] Run cells in order: 0 → 1 → 1.5 → 2 → 3 → 4 → 5 → 6A → 6B → 6C
- [ ] Cell 4 validation passes (batch shapes, value ranges)
- [ ] Check GPU memory in Cell 7 during training

---

## 🎯 Expected Results

| Model | Target PSNR | Expected SSIM |
|-------|-------------|---------------|
| Swin2SR | 28.5+ dB | 0.82+ |
| HAT-M | 29.0+ dB | 0.84+ |
| HAT-L (Urban) | 29.5+ dB | 0.85+ |
| HAT-S | 28.0+ dB | 0.80+ |
| Real-ESRGAN | 27.5+ dB | 0.78+ |

> **Note:** Real-ESRGAN optimizes for perceptual quality over PSNR.

---

## 🔍 Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in Cell 3
- Increase `gradient_accumulation_steps` to maintain effective batch

### Non-contiguous Tensor Error
- Already fixed in Cell 2 with `np.ascontiguousarray()`

### Batch Size Mismatch in Assertions
- Check that `drop_last=True` in train_loader
- Validation may have smaller final batch - this is normal

### Model Loading Errors
- HAT models: Ensure `strict=False` in `load_state_dict()`
- Real-ESRGAN: Uses `params_ema` key, not `params`

---

*Generated by GitHub Copilot - Claude Opus 4.5*
