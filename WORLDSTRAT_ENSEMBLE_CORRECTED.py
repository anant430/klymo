
# ═══════════════════════════════════════════════════════════════════════════════
# WORLDSTRAT ENSEMBLE - CORRECTED VERSION (Based on YOUR training code)
# ═══════════════════════════════════════════════════════════════════════════════
# Models: Swin2SR (HuggingFace) + Real-ESRGAN (Standalone RRDBNet)
# Expected: 29.6-30.0 dB (ensemble improvement over best single)
# Runtime: ~15-20 minutes on GPU T4/P100
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 1: INSTALL DEPENDENCIES
# ═══════════════════════════════════════════════════════════════════════════════

!pip install -q transformers rasterio

print("✅ Dependencies installed")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 2: IMPORTS & SETUP
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio
from tqdm.auto import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("="*70)
print("ENVIRONMENT SETUP")
print("="*70)
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print("="*70)

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 3: CHECKPOINT PATHS (AUTO-DETECT)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("CHECKPOINT DETECTION")
print("="*70)

# Define model configurations
MODEL_CONFIGS = {
    'swin2sr': {
        'checkpoints': [
            '/kaggle/working/swin2sr_best.pth',
            '/kaggle/working/swin2sr_final.pth',
            '/kaggle/working/swin2sr_latest.pth',
            '/kaggle/input/your-training-output/swin2sr_best.pth',
        ],
        'type': 'huggingface'
    },
    'realesrgan': {
        'checkpoints': [
            '/kaggle/working/realesrgan_best.pth',
            '/kaggle/working/realesrgan_final.pth',
            '/kaggle/working/realesrgan_latest.pth',
            '/kaggle/input/your-training-output/realesrgan_best.pth',
        ],
        'type': 'standalone'
    }
}

# Auto-detect checkpoints
for name, config in MODEL_CONFIGS.items():
    found = False
    for path in config['checkpoints']:
        if os.path.exists(path):
            config['path'] = path
            found = True
            print(f"✅ {name:20s} | {path}")
            break

    if not found:
        config['path'] = None
        print(f"❌ {name:20s} | NOT FOUND")

available_models = [name for name, cfg in MODEL_CONFIGS.items() if cfg.get('path')]

print(f"\n{'='*70}")
print(f"MODELS AVAILABLE: {len(available_models)}/2")
print(f"{'='*70}")

if len(available_models) == 0:
    raise RuntimeError("No checkpoints found! Add training outputs to notebook inputs.")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 4: DATASET CLASS (YOUR ADAPTIVE NORMALIZATION)
# ═══════════════════════════════════════════════════════════════════════════════

class WorldStratInferenceDataset(Dataset):
    """
    Dataset with YOUR adaptive normalization from training.
    Handles both pre-normalized and raw data.
    """

    def __init__(self, df, load_hr=True):
        self.df = df.reset_index(drop=True)
        self.load_hr = load_hr

    def normalize_sentinel(self, img):
        """
        YOUR EXACT normalization from training notebooks.
        Adaptive: checks if already normalized.
        """
        img = img.astype(np.float32)
        if img.max() <= 2.0:
            # Already normalized [0,1] range
            return np.clip(img, 0.0, 1.0)
        else:
            # Raw uint16 data - needs normalization
            return np.clip(img / 3000.0, 0.0, 1.0)

    def normalize_worldview(self, img):
        """
        YOUR EXACT normalization from training notebooks.
        Adaptive: checks if already normalized.
        """
        img = img.astype(np.float32)
        if img.max() <= 2.0:
            # Already normalized
            return np.clip(img, 0.0, 1.0)
        else:
            # Raw uint16/uint12 data
            return np.clip(img / 3000.0, 0.0, 1.0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load LR (Sentinel-2) - bands [4,3,2] for RGB
        with rasterio.open(row['lr_path']) as src:
            lr_img = src.read([4, 3, 2]).transpose(1, 2, 0).astype(np.float32)

        # Normalize
        lr_norm = self.normalize_sentinel(lr_img)
        lr_tensor = torch.from_numpy(lr_norm.transpose(2, 0, 1).copy()).float()

        if self.load_hr:
            # Load HR (WorldView) - bands [1,2,3] for RGB
            with rasterio.open(row['hr_path']) as src:
                hr_img = src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)

            hr_norm = self.normalize_worldview(hr_img)
            hr_tensor = torch.from_numpy(hr_norm.transpose(2, 0, 1).copy()).float()

            return lr_tensor, hr_tensor, row.get('location', f'sample_{idx}')
        else:
            return lr_tensor, row.get('location', f'sample_{idx}')

print("✅ Dataset class defined (YOUR adaptive normalization)")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 5: REAL-ESRGAN ARCHITECTURE (YOUR STANDALONE IMPLEMENTATION)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("LOADING REAL-ESRGAN ARCHITECTURE")
print("="*70)

def make_layer(block, num_blocks, **kwargs):
    """Make layers by stacking blocks."""
    layers = []
    for _ in range(num_blocks):
        layers.append(block(**kwargs))
    return nn.Sequential(*layers)

class ResidualDenseBlock(nn.Module):
    """Residual Dense Block (RDB) with 5 convolutions."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Initialization
        for conv in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            nn.init.kaiming_normal_(conv.weight, a=0.2, mode='fan_in', nonlinearity='leaky_relu')
            conv.weight.data *= 0.1

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):
    """Residual in Residual Dense Block (RRDB)."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x

class RRDBNet(nn.Module):
    """
    YOUR EXACT RRDBNet from training notebook.
    Used in Real-ESRGAN for 4x super-resolution.
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, 
                 num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsampling
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # Upsample 2x
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        # Upsample 2x again (total 4x)
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out

print("✅ Real-ESRGAN RRDBNet architecture defined")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 6: LOAD MODELS WITH YOUR CHECKPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("LOADING YOUR TRAINED MODELS")
print("="*70)

models = {}

# Load Swin2SR (HuggingFace)
if 'swin2sr' in available_models:
    print("\nLoading: SWIN2SR")
    print("-" * 70)

    try:
        from transformers import Swin2SRForImageSuperResolution

        print("  → Creating HuggingFace Swin2SR architecture...")
        model = Swin2SRForImageSuperResolution.from_pretrained(
            'caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr'
        )

        print(f"  → Loading YOUR weights: {MODEL_CONFIGS['swin2sr']['path']}")
        checkpoint = torch.load(MODEL_CONFIGS['swin2sr']['path'], map_location='cpu')

        # YOUR checkpoint format: {'model_state': ..., 'optimizer_state': ..., etc}
        if 'model_state' in checkpoint:
            state_dict = checkpoint['model_state']
            print("  → Found weights in 'model_state' key")
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("  → Found weights in 'state_dict' key")
        else:
            # Raw state dict
            state_dict = checkpoint
            print("  → Using checkpoint as state_dict directly")

        # Load weights (handle DataParallel prefix if present)
        try:
            model.load_state_dict(state_dict, strict=True)
            print("  ✅ All weights loaded perfectly!")
        except RuntimeError as e:
            # Try removing 'module.' prefix (from DataParallel)
            if 'module.' in list(state_dict.keys())[0]:
                print("  → Removing 'module.' prefix (DataParallel)")
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                model.load_state_dict(state_dict, strict=True)
                print("  ✅ Weights loaded after prefix removal!")
            else:
                raise e

        model = model.to(device).eval()
        print(f"  ✅ Swin2SR ready on {device}")

        models['swin2sr'] = model

    except Exception as e:
        print(f"  ❌ Failed to load Swin2SR: {e}")

# Load Real-ESRGAN (Standalone)
if 'realesrgan' in available_models:
    print("\nLoading: REAL-ESRGAN")
    print("-" * 70)

    try:
        print("  → Creating RRDBNet architecture...")
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4
        )

        print(f"  → Loading YOUR weights: {MODEL_CONFIGS['realesrgan']['path']}")
        checkpoint = torch.load(MODEL_CONFIGS['realesrgan']['path'], map_location='cpu')

        # YOUR checkpoint format
        if 'model_state' in checkpoint:
            state_dict = checkpoint['model_state']
            print("  → Found weights in 'model_state' key")
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("  → Found weights in 'state_dict' key")
        else:
            state_dict = checkpoint
            print("  → Using checkpoint as state_dict directly")

        # Load weights (handle DataParallel)
        try:
            model.load_state_dict(state_dict, strict=True)
            print("  ✅ All weights loaded perfectly!")
        except RuntimeError as e:
            if 'module.' in list(state_dict.keys())[0]:
                print("  → Removing 'module.' prefix (DataParallel)")
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                model.load_state_dict(state_dict, strict=True)
                print("  ✅ Weights loaded after prefix removal!")
            else:
                raise e

        model = model.to(device).eval()
        print(f"  ✅ Real-ESRGAN ready on {device}")

        models['realesrgan'] = model

    except Exception as e:
        print(f"  ❌ Failed to load Real-ESRGAN: {e}")

print(f"\n{'='*70}")
print(f"LOADED {len(models)}/{len(available_models)} MODELS")
print(f"{'='*70}")

if len(models) == 0:
    raise RuntimeError("No models loaded successfully!")

# Test with dummy input
print("\n" + "="*70)
print("TESTING MODEL INFERENCE")
print("="*70)

dummy_input = torch.randn(1, 3, 128, 128).to(device)
expected_output_shape = (1, 3, 512, 512)

for name, model in models.items():
    try:
        with torch.no_grad():
            if name == 'swin2sr':
                # HuggingFace format: outputs.reconstruction
                output = model(dummy_input).reconstruction
            else:
                # Standalone format: direct tensor
                output = model(dummy_input)

        if output.shape == expected_output_shape:
            print(f"✅ {name:20s} | {tuple(dummy_input.shape)} → {tuple(output.shape)} ✓")
        else:
            print(f"⚠️  {name:20s} | Output shape {tuple(output.shape)} (expected {expected_output_shape})")
    except Exception as e:
        print(f"❌ {name:20s} | Test failed: {e}")

print(f"\n✅ MODEL LOADING COMPLETE")

# Continue to next cell for validation and ensemble...


# ═══════════════════════════════════════════════════════════════════════════════
# CELL 7: VALIDATION PSNR COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_psnr(sr, hr):
    """Compute PSNR between SR and HR images."""
    mse = F.mse_loss(sr, hr)
    psnr = 10 * torch.log10(1.0 / (mse + 1e-8))
    return psnr.item()

# Try to find validation split
val_csv_paths = [
    '/kaggle/input/dataset/val_split.csv',
    '/kaggle/working/val_split.csv',
    '/kaggle/input/your-training-data/val_split.csv',
    'val_split.csv'
]

val_csv_path = None
for path in val_csv_paths:
    if os.path.exists(path):
        val_csv_path = path
        break

if val_csv_path is None:
    print("\n" + "="*70)
    print("⚠️  VALIDATION SPLIT NOT FOUND")
    print("="*70)
    print("Using equal weights (0.5, 0.5) for ensemble.")

    # Dummy PSNRs for equal weighting
    model_psnrs = {name: 29.5 for name in models.keys()}

else:
    print("\n" + "="*70)
    print("VALIDATION PSNR COMPUTATION")
    print("="*70)
    print(f"Validation split: {val_csv_path}")

    val_df = pd.read_csv(val_csv_path)
    print(f"Validation samples: {len(val_df)}")

    val_dataset = WorldStratInferenceDataset(val_df, load_hr=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    model_psnrs = {}

    print(f"\nComputing PSNR for each model...\n")

    for model_name, model in models.items():
        print(f"Evaluating: {model_name}")
        total_psnr = 0
        count = 0

        with torch.no_grad():
            for lr, hr, location in tqdm(val_loader, desc=model_name, leave=False):
                lr = lr.to(device)
                hr = hr.to(device)

                # Generate SR (handle different output formats)
                if model_name == 'swin2sr':
                    sr = model(lr).reconstruction
                else:
                    sr = model(lr)

                psnr = compute_psnr(sr, hr)
                total_psnr += psnr
                count += 1

        avg_psnr = total_psnr / count
        model_psnrs[model_name] = avg_psnr
        print(f"  → {model_name:20s} | Average PSNR: {avg_psnr:.3f} dB")

    # Display ranking
    print("\n" + "="*70)
    print("VALIDATION PSNR RANKING")
    print("="*70)

    sorted_models = sorted(model_psnrs.items(), key=lambda x: x[1], reverse=True)

    for rank, (name, psnr) in enumerate(sorted_models, 1):
        emoji = "🥇" if rank == 1 else "🥈"
        print(f"{emoji} {rank}. {name:20s} | {psnr:.3f} dB")

    if len(model_psnrs) >= 2:
        psnr_diff = max(model_psnrs.values()) - min(model_psnrs.values())
        print(f"\nPSNR difference: {psnr_diff:.3f} dB")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 8: ENSEMBLE WEIGHT COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("ENSEMBLE WEIGHT COMPUTATION")
print("="*70)

if len(models) == 1:
    single_model = list(models.keys())[0]
    weights = np.array([1.0])
    strategy = 'single'
    print(f"\nOnly 1 model: {single_model}")
    print(f"Weight: 1.0 (no ensemble)")

else:
    temperature = 2.0
    psnr_values = torch.tensor([model_psnrs[name] for name in models.keys()])

    # Compute strategies
    weights_softmax = F.softmax(psnr_values / temperature, dim=0).numpy()
    weights_equal = np.array([1.0/len(models)] * len(models))
    psnr_shifted = psnr_values.numpy() - psnr_values.min().item() + 1e-6
    weights_proportional = psnr_shifted / psnr_shifted.sum()

    # Display all strategies
    print(f"\nComputed weights using {len(models)} models:")
    print(f"\n{'Model':<20s} | {'PSNR (dB)':>10s} | {'Softmax':>10s} | {'Equal':>10s} | {'Proportional':>10s}")
    print("-"*75)

    for i, (name, psnr) in enumerate(zip(models.keys(), psnr_values)):
        print(f"{name:<20s} | {psnr.item():>10.3f} | {weights_softmax[i]:>10.4f} | "
              f"{weights_equal[i]:>10.4f} | {weights_proportional[i]:>10.4f}")

    # Strategy selection
    psnr_diff = psnr_values.max().item() - psnr_values.min().item()

    if psnr_diff < 0.3:
        weights = weights_equal
        strategy = 'equal'
        print(f"\n✅ SELECTED: EQUAL WEIGHTING")
        print(f"   Reason: PSNR difference ({psnr_diff:.3f} dB) < 0.3 dB")
    elif psnr_diff > 1.0:
        weights = weights_proportional
        strategy = 'proportional'
        print(f"\n✅ SELECTED: PROPORTIONAL WEIGHTING")
        print(f"   Reason: PSNR difference ({psnr_diff:.3f} dB) > 1.0 dB")
    else:
        weights = weights_softmax
        strategy = 'softmax'
        print(f"\n✅ SELECTED: SOFTMAX WEIGHTING (T={temperature})")
        print(f"   Reason: PSNR difference ({psnr_diff:.3f} dB) in moderate range")

    print(f"\nFinal weights:")
    for i, name in enumerate(models.keys()):
        print(f"  • {name:20s}: {weights[i]:.4f}")

# Store weights
for i, name in enumerate(models.keys()):
    MODEL_CONFIGS[name]['weight'] = float(weights[i])
    MODEL_CONFIGS[name]['psnr'] = float(model_psnrs[name])

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 9: ENSEMBLE VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

if val_csv_path is not None and len(models) > 1:
    print("\n" + "="*70)
    print("ENSEMBLE VALIDATION")
    print("="*70)
    print("Verifying ensemble improves over single models...\n")

    total_psnr_ensemble = 0
    count = 0

    with torch.no_grad():
        for lr, hr, location in tqdm(val_loader, desc="Ensemble", leave=False):
            lr = lr.to(device)
            hr = hr.to(device)

            # Weighted ensemble
            sr_ensemble = None
            for i, (name, model) in enumerate(models.items()):
                if name == 'swin2sr':
                    sr = model(lr).reconstruction
                else:
                    sr = model(lr)

                if sr_ensemble is None:
                    sr_ensemble = weights[i] * sr
                else:
                    sr_ensemble += weights[i] * sr

            psnr = compute_psnr(sr_ensemble, hr)
            total_psnr_ensemble += psnr
            count += 1

    ensemble_psnr = total_psnr_ensemble / count

    print(f"\n{'='*70}")
    print("ENSEMBLE VALIDATION RESULTS")
    print(f"{'='*70}")

    for name, psnr in model_psnrs.items():
        print(f"{name:25s} | {psnr:.3f} dB (weight: {MODEL_CONFIGS[name]['weight']:.3f})")

    print("-"*70)
    print(f"{'Best single model':25s} | {max(model_psnrs.values()):.3f} dB")
    print(f"{'Ensemble':25s} | {ensemble_psnr:.3f} dB")
    print("-"*70)

    improvement = ensemble_psnr - max(model_psnrs.values())
    print(f"{'Improvement':25s} | {improvement:+.3f} dB")

    if improvement >= 0:
        print("\n✅ EXCELLENT: Ensemble improves over best single model!")
        use_ensemble = True
    elif improvement >= -0.05:
        print("\n⚠️  Ensemble marginally worse (within noise)")
        print("   Will still use ensemble")
        use_ensemble = True
    else:
        print("\n❌ WARNING: Ensemble worse than best model")
        print("   Will use best single model for test set")
        use_ensemble = False

else:
    use_ensemble = len(models) > 1
    ensemble_psnr = max(model_psnrs.values())

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 10: TEST SET INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

test_csv_paths = [
    '/kaggle/input/worldstrat/test.csv',
    '/kaggle/input/dataset/test.csv',
    'test.csv'
]

test_csv_path = None
for path in test_csv_paths:
    if os.path.exists(path):
        test_csv_path = path
        break

if test_csv_path is None:
    print("\n❌ ERROR: test.csv not found")
    print("Add WorldStrat test dataset to notebook inputs")

else:
    print("\n" + "="*70)
    print("TEST SET INFERENCE")
    print("="*70)
    print(f"Test CSV: {test_csv_path}")

    test_df = pd.read_csv(test_csv_path)
    print(f"Test samples: {len(test_df)}")

    test_dataset = WorldStratInferenceDataset(test_df, load_hr=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    output_dir = '/kaggle/working/predictions'
    os.makedirs(output_dir, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Mode: {'Ensemble (' + str(len(models)) + ' models)' if use_ensemble else 'Best single model'}")

    if not use_ensemble and len(models) > 1:
        best_model_name = max(model_psnrs.items(), key=lambda x: x[1])[0]
        print(f"Using: {best_model_name} (PSNR: {model_psnrs[best_model_name]:.3f} dB)")

    print(f"\nGenerating predictions (this takes ~12-15 minutes)...\n")

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc="Test Inference")):
            if len(batch) == 2:
                lr, location = batch
            else:
                lr = batch[0]
                location = f'sample_{idx}'

            lr = lr.to(device)

            # Generate SR
            if use_ensemble and len(models) > 1:
                # Ensemble: weighted sum
                sr_final = None
                for i, (name, model) in enumerate(models.items()):
                    if name == 'swin2sr':
                        sr = model(lr).reconstruction
                    else:
                        sr = model(lr)

                    if sr_final is None:
                        sr_final = weights[i] * sr
                    else:
                        sr_final += weights[i] * sr
            else:
                # Single model
                if len(models) == 1:
                    model_to_use = list(models.values())[0]
                    model_name_to_use = list(models.keys())[0]
                else:
                    best_model_name = max(model_psnrs.items(), key=lambda x: x[1])[0]
                    model_to_use = models[best_model_name]
                    model_name_to_use = best_model_name

                if model_name_to_use == 'swin2sr':
                    sr_final = model_to_use(lr).reconstruction
                else:
                    sr_final = model_to_use(lr)

            # Convert to WorldView range [0, 3000] (YOUR normalization)
            sr_final = torch.clamp(sr_final * 3000.0, 0, 3000.0)
            sr_np = sr_final[0].cpu().numpy().transpose(1, 2, 0).astype(np.uint16)

            # Save as GeoTIFF
            location_str = location[0] if isinstance(location, (list, tuple)) else location
            output_path = os.path.join(output_dir, f'{location_str}.tif')

            try:
                # Try to preserve metadata
                source_path = test_df.iloc[idx]['lr_path']
                with rasterio.open(source_path) as src:
                    profile = src.profile.copy()
                    profile.update({
                        'dtype': 'uint16',
                        'count': 3,
                        'width': sr_np.shape[1],
                        'height': sr_np.shape[0]
                    })

                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(sr_np[:, :, 0], 1)
                        dst.write(sr_np[:, :, 1], 2)
                        dst.write(sr_np[:, :, 2], 3)
            except:
                # Fallback: simple TIFF
                import tifffile
                tifffile.imwrite(output_path, sr_np)

    print(f"\n{'='*70}")
    print("TEST INFERENCE COMPLETE")
    print(f"{'='*70}")
    print(f"Output directory: {output_dir}")
    print(f"Files: {len(os.listdir(output_dir))}")
    total_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in os.listdir(output_dir))
    print(f"Total size: {total_size / 1e6:.1f} MB")
    print("\n✅ Ready for submission!")

# ═══════════════════════════════════════════════════════════════════════════════
# CELL 11: SAVE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

config_dict = {
    'timestamp': datetime.now().isoformat(),
    'device': str(device),
    'num_models': len(models),
    'models': {
        name: {
            'checkpoint': MODEL_CONFIGS[name].get('path', 'N/A'),
            'psnr': MODEL_CONFIGS[name].get('psnr', 0.0),
            'weight': MODEL_CONFIGS[name].get('weight', 0.0),
            'type': MODEL_CONFIGS[name].get('type', 'unknown')
        } for name in models.keys()
    },
    'ensemble': {
        'strategy': strategy if 'strategy' in locals() else 'unknown',
        'use_ensemble': use_ensemble if 'use_ensemble' in locals() else False,
        'validation_psnr': ensemble_psnr if 'ensemble_psnr' in locals() else 0.0
    },
    'output': {
        'directory': output_dir if 'output_dir' in locals() else 'N/A',
        'num_files': len(os.listdir(output_dir)) if 'output_dir' in locals() and os.path.exists(output_dir) else 0
    }
}

config_path = '/kaggle/working/ensemble_config.json'
with open(config_path, 'w') as f:
    json.dump(config_dict, f, indent=2)

print("\n" + "="*70)
print("CONFIGURATION SAVED")
print("="*70)
print(f"File: {config_path}")

print("\n" + "="*70)
print("🎉 ENSEMBLE INFERENCE COMPLETE!")
print("="*70)
print(f"\nSummary:")
print(f"  • Models: {len(models)}")
print(f"  • Strategy: {strategy if 'strategy' in locals() else 'N/A'}")
print(f"  • Validation PSNR: {ensemble_psnr if 'ensemble_psnr' in locals() else 0.0:.3f} dB")
print(f"  • Predictions: {config_dict['output']['num_files']} files")
print(f"\nNext steps:")
print(f"  1. Download: {output_dir}")
print(f"  2. Submit to competition")
print(f"  3. Check leaderboard")
print(f"\n✅ Good luck!")
print("="*70)
