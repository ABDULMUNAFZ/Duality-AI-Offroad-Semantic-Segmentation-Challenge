"""
╔══════════════════════════════════════════════════════════════╗
║      10-EPOCH HACKATHON WINNER — 2857 SAMPLES EDITION       ║
║      Trains in < 5 minutes on any modern GPU                ║
║      Expected: 0.45-0.60 val IoU                            ║
╠══════════════════════════════════════════════════════════════╣
║  SPEED STRATEGY                                              ║
║  Epochs 1-7 : backbone FROZEN  → ~7 sec/epoch               ║
║  Epochs 8-10: backbone UNFROZEN last 4 blocks → ~20s/ep     ║
║  Total training: ~2-3 minutes on RTX 3060+                  ║
║                                                              ║
║  WIN STRATEGY                                                ║
║  Lovász-Softmax: directly optimises IoU                      ║
║  OHEM: focus gradient on hardest pixels only                 ║
║  Boundary CE: 5x loss weight at class edges                  ║
║  LLRD: layer-wise LR decay prevents forgetting               ║
║  EMA weights: free ensemble at eval                          ║
║  Multi-scale TTA: 6-view final inference                     ║
║  Top-3 checkpoint ensemble: final submission boost           ║
╚══════════════════════════════════════════════════════════════╝
"""

import os, sys, cv2, math, time, heapq, random, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import albumentations as A
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')


# ============================================================
# 1. FORCE GPU
# ============================================================

def require_gpu():
    if not torch.cuda.is_available():
        print("\n" + "!"*48)
        print("  NO GPU DETECTED. Script will exit.")
        print("  Colab:  Runtime -> Change runtime type -> GPU")
        print("  Kaggle: Settings -> Accelerator -> GPU")
        print("!"*48)
        sys.exit(1)

    idx  = torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    vram = torch.cuda.get_device_properties(idx).total_memory / 1e9
    cc   = torch.cuda.get_device_capability(idx)
    bf16 = cc >= (8, 0)
    cmp  = cc >= (8, 0)

    print(f"\n{'='*50}")
    print(f"  GPU    : {name}")
    print(f"  VRAM   : {vram:.1f} GB   CC: {cc[0]}.{cc[1]}")
    print(f"  BF16   : {'YES' if bf16 else 'NO (using FP16)'}")
    print(f"  Compile: {'YES' if cmp else 'NO'}")
    print(f"{'='*50}\n")
    return torch.device('cuda'), bf16, cmp


DEVICE, USE_BF16, USE_COMPILE = require_gpu()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16


# ============================================================
# 2. CONFIG
# ============================================================

class Config:
    TRAIN_DIR = 'train'
    VAL_DIR   = 'val'
    OUT_DIR   = 'outputs'
    CKPT_DIR  = 'checkpoints'

    N_CLASSES  = 10
    IGNORE_IDX = 255

    # vits14 = 384-dim, fast. Change to vitb14_reg if VRAM > 10GB
    BACKBONE     = 'vits14'
    DINO_LAYERS  = [3, 6, 9, 11]
    DECODER_DIM  = 256

    # Resolution: 280 = 20 patches x 14px (fast + detailed)
    IMG_H = 280
    IMG_W = 280

    # HARD LOCK: 10 epochs only
    EPOCHS          = 10
    FREEZE_EPOCHS   = 7    # epochs with backbone frozen (fast ~7s/ep)
    UNFREEZE_BLOCKS = 4    # blocks to unfreeze at epoch 8

    BATCH_SIZE   = 16
    NUM_WORKERS  = 4

    # Learning rates
    HEAD_LR      = 4e-4
    BACKBONE_LR  = 3e-5
    LLRD         = 0.75
    WEIGHT_DECAY = 1e-2
    GRAD_CLIP    = 1.0

    # Loss weights
    LOVASZ_W     = 1.0
    CE_W         = 0.5
    BOUNDARY_W   = 0.3
    AUX1_W       = 0.3
    AUX2_W       = 0.15
    LABEL_SMOOTH = 0.05
    OHEM_THRESH  = 0.65
    OHEM_MIN_PX  = 30000
    BND_KERNEL   = 5
    BND_PENALTY  = 5.0

    EMA_DECAY    = 0.9995
    TOP_K        = 3

    COMPILE      = USE_COMPILE
    COMPILE_MODE = 'reduce-overhead'
    SEED         = 42


def setup(cfg):
    assert cfg.EPOCHS == 10, f"EPOCHS must be 10! Got {cfg.EPOCHS}"
    random.seed(cfg.SEED); np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED); torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True
    torch.set_float32_matmul_precision('high')
    os.makedirs(cfg.OUT_DIR,  exist_ok=True)
    os.makedirs(cfg.CKPT_DIR, exist_ok=True)
    print(f"  10 epochs locked | frozen={cfg.FREEZE_EPOCHS} epochs | "
          f"then unfreeze {cfg.UNFREEZE_BLOCKS} blocks")


# ============================================================
# 3. MASK CONVERSION
# ============================================================

RAW2CLS = {0:0, 100:1, 200:2, 300:3, 500:4,
           550:5, 700:6, 800:7, 7100:8, 10000:9}
CLASS_NAMES = ['Background','Trees','Lush Bushes','Dry Grass',
               'Dry Bushes','Gnd Clutter','Logs','Rocks','Landscape','Sky']

def convert_mask(pil_mask, ignore=255):
    arr = np.array(pil_mask, dtype=np.int32)
    out = np.full_like(arr, ignore, dtype=np.uint8)
    for raw, cls in RAW2CLS.items():
        out[arr == raw] = cls
    return out


# ============================================================
# 4. AUGMENTATION
# ============================================================

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

def get_train_aug(h, w, ignore=255):
    return A.Compose([
        A.RandomResizedCrop(size=(h, w), scale=(0.4, 1.0), ratio=(0.75, 1.33)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.15),
        A.RandomRotate90(p=0.25),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2,
                           rotate_limit=20,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.4),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=10, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.30, p=1.0),
        ], p=0.35),
        A.OneOf([
            A.ColorJitter(brightness=0.4, contrast=0.4,
                          saturation=0.4, hue=0.15, p=1.0),
            A.RandomBrightnessContrast(0.3, 0.3, p=1.0),
        ], p=0.80),
        A.CLAHE(clip_limit=4.0, p=0.30),
        A.GaussianBlur(blur_limit=(3, 7), p=0.25),
        A.GaussNoise(std_range=(0.01, 0.06), p=0.20),
        A.RandomShadow(p=0.20),
        A.ToGray(p=0.06),
        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(h // 20, h // 8),
            hole_width_range=(w // 20, w // 8),
            fill=0, fill_mask=ignore, p=0.30),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

def get_val_aug(h, w):
    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


# ============================================================
# 5. DATASET
# ============================================================

class SegDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.img_dir   = os.path.join(data_dir, 'Color_Images')
        self.msk_dir   = os.path.join(data_dir, 'Segmentation')
        self.ids       = sorted(os.listdir(self.img_dir))
        self.transform = transform

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img  = np.array(Image.open(os.path.join(self.img_dir, name)).convert('RGB'))
        msk  = convert_mask(Image.open(os.path.join(self.msk_dir, name)))
        if self.transform:
            r   = self.transform(image=img, mask=msk)
            img = r['image']
            msk = r['mask'].long()
        return img, msk


# ============================================================
# 6. CLASS WEIGHTS
# ============================================================

def get_class_weights(train_dir, n_cls, max_scan=300, device='cpu'):
    msk_dir = os.path.join(train_dir, 'Segmentation')
    files   = sorted(os.listdir(msk_dir))[:max_scan]
    counts  = np.zeros(n_cls, dtype=np.float64)
    for f in tqdm(files, desc='  Class scan', leave=False, ncols=60):
        m = convert_mask(Image.open(os.path.join(msk_dir, f)))
        for c in range(n_cls):
            counts[c] += (m == c).sum()
    counts = np.maximum(counts, 1)
    freq   = counts / counts.sum()
    w      = np.median(freq) / freq
    w      = w / w.sum() * n_cls
    print(f"  Class weights: {np.round(w, 2)}")
    return torch.tensor(w, dtype=torch.float32, device=device)


# ============================================================
# 7. LOSSES
# ============================================================

def _lovasz_grad(gt_sorted):
    n   = len(gt_sorted)
    gts = gt_sorted.sum()
    isec = gts - gt_sorted.float().cumsum(0)
    uni  = gts + (1.0 - gt_sorted).float().cumsum(0)
    iou  = 1.0 - isec / uni
    if n > 1: iou[1:] = iou[1:] - iou[:-1]
    return iou

class LovaszLoss(nn.Module):
    def __init__(self, ignore=255):
        super().__init__()
        self.ignore = ignore

    def forward(self, logits, targets):
        B, C, H, W = logits.shape
        probs   = F.softmax(logits, dim=1).permute(0,2,3,1).reshape(-1, C)
        targets = targets.reshape(-1)
        valid   = targets != self.ignore
        probs, targets = probs[valid], targets[valid]
        if targets.numel() == 0: return logits.sum() * 0.0
        losses = []
        for c in range(C):
            fg = (targets == c).float()
            if fg.sum() == 0: continue
            err = (fg - probs[:, c]).abs()
            err_s, perm = torch.sort(err, descending=True)
            losses.append(torch.dot(err_s, _lovasz_grad(fg[perm])))
        return torch.stack(losses).mean() if losses else logits.sum() * 0.0

class OHEMLoss(nn.Module):
    def __init__(self, thresh=0.65, min_px=30000,
                 weight=None, smooth=0.05, ignore=255):
        super().__init__()
        self.thresh = thresh; self.min_px = min_px
        self.weight = weight; self.smooth = smooth; self.ignore = ignore

    def forward(self, logits, targets):
        px    = F.cross_entropy(logits, targets, weight=self.weight,
                                ignore_index=self.ignore,
                                label_smoothing=self.smooth,
                                reduction='none').view(-1)
        valid = targets.view(-1) != self.ignore
        px    = px[valid]
        if px.numel() == 0: return logits.sum() * 0.0
        s, _  = torch.sort(px, descending=True)
        n     = max(self.min_px, int((px > self.thresh).sum().item()))
        n     = min(n, px.numel())
        return px[px >= s[n-1].detach()].mean()

class BoundaryLoss(nn.Module):
    def __init__(self, penalty=5.0, ksize=5, weight=None, ignore=255):
        super().__init__()
        self.penalty = penalty; self.weight = weight
        self.ignore  = ignore
        self.kernel  = np.ones((ksize, ksize), np.uint8)

    def _bnd(self, t):
        B, H, W = t.shape
        out = torch.zeros(B, H, W, device=t.device)
        tnp = t.cpu().numpy().astype(np.uint8)
        for b in range(B):
            d = cv2.dilate(tnp[b], self.kernel)
            e = cv2.erode(tnp[b],  self.kernel)
            out[b] = torch.from_numpy(
                ((d.astype(np.int32) - e.astype(np.int32)) != 0).astype(np.float32))
        return out

    def forward(self, logits, targets):
        px = F.cross_entropy(logits, targets, weight=self.weight,
                              ignore_index=self.ignore, reduction='none')
        w  = 1.0 + (self.penalty - 1.0) * self._bnd(targets)
        return (px * w).sum() / w.sum().clamp(min=1.0)

class WinLoss(nn.Module):
    def __init__(self, cfg, cw):
        super().__init__()
        self.lovasz   = LovaszLoss(ignore=cfg.IGNORE_IDX)
        self.ohem     = OHEMLoss(thresh=cfg.OHEM_THRESH, min_px=cfg.OHEM_MIN_PX,
                                  weight=cw, smooth=cfg.LABEL_SMOOTH,
                                  ignore=cfg.IGNORE_IDX)
        self.boundary = BoundaryLoss(penalty=cfg.BND_PENALTY, ksize=cfg.BND_KERNEL,
                                      weight=cw, ignore=cfg.IGNORE_IDX)
        self.aux_ce   = nn.CrossEntropyLoss(weight=cw, ignore_index=cfg.IGNORE_IDX,
                                             label_smoothing=cfg.LABEL_SMOOTH)
        self.lw=cfg.LOVASZ_W; self.cw=cfg.CE_W; self.bw=cfg.BOUNDARY_W
        self.a1=cfg.AUX1_W;   self.a2=cfg.AUX2_W

    def forward(self, main, a1, a2, targets):
        loss = (  self.lw * self.lovasz(main, targets)
                + self.cw * self.ohem(main, targets)
                + self.bw * self.boundary(main, targets))
        if a1 is not None: loss = loss + self.a1 * self.aux_ce(a1, targets)
        if a2 is not None: loss = loss + self.a2 * self.aux_ce(a2, targets)
        return loss


# ============================================================
# 8. DECODER
# ============================================================

class CbG(nn.Module):
    def __init__(self, ic, oc, k=3, p=1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(ic, oc, k, padding=p, bias=False),
            nn.BatchNorm2d(oc), nn.GELU())
    def forward(self, x): return self.f(x)

class Decoder(nn.Module):
    def __init__(self, embed_dim, n_layers, n_cls, dim=256):
        super().__init__()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Linear(embed_dim, dim), nn.GELU())
            for _ in range(n_layers)])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * n_layers, dim, 1, bias=False),
            nn.BatchNorm2d(dim), nn.GELU(), nn.Dropout2d(0.1))
        self.aux1 = nn.Conv2d(dim,    n_cls, 1)
        self.up1  = nn.Sequential(CbG(dim,    dim//2), CbG(dim//2, dim//2))
        self.aux2 = nn.Conv2d(dim//2, n_cls, 1)
        self.up2  = nn.Sequential(CbG(dim//2, dim//4), CbG(dim//4, dim//4))
        self.up3  = nn.Sequential(CbG(dim//4, dim//4), CbG(dim//4, dim//4))
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(dim//4, n_cls, 1))
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, feats, th, tw, tgt):
        B = feats[0].shape[0]
        maps = []
        for f, p in zip(feats, self.proj):
            x = p(f).reshape(B, th, tw, -1).permute(0,3,1,2).contiguous()
            maps.append(x)
        x  = self.fuse(torch.cat(maps, 1))
        a1 = F.interpolate(self.aux1(x), tgt, mode='bilinear', align_corners=False)
        x  = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x  = self.up1(x)
        a2 = F.interpolate(self.aux2(x), tgt, mode='bilinear', align_corners=False)
        x  = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x  = self.up2(x)
        x  = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x  = self.up3(x)
        out = F.interpolate(self.head(x), tgt, mode='bilinear', align_corners=False)
        if self.training: return out, a1, a2
        return out


# ============================================================
# 9. OPTIMIZER WITH LLRD
# ============================================================

def make_optimizer(model, backbone, cfg, backbone_frozen):
    groups = [{'params': list(model.parameters()),
               'lr': cfg.HEAD_LR, 'name': 'head'}]
    if not backbone_frozen:
        n = len(backbone.blocks)
        start = n - cfg.UNFREEZE_BLOCKS
        for i in range(start, n):
            lr = cfg.BACKBONE_LR * (cfg.LLRD ** (n - 1 - i))
            groups.append({'params': list(backbone.blocks[i].parameters()),
                           'lr': lr, 'name': f'blk{i}'})
        if hasattr(backbone, 'norm'):
            groups.append({'params': list(backbone.norm.parameters()),
                           'lr': cfg.BACKBONE_LR, 'name': 'norm'})
    return optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY, betas=(0.9, 0.999))


# ============================================================
# 10. COSINE LR SCHEDULER
# ============================================================

class CosineScheduler:
    def __init__(self, opt, total_steps, min_frac=0.01):
        self.opt      = opt
        self.total    = total_steps
        self.base_lrs = [g['lr'] for g in opt.param_groups]
        self.min_lrs  = [lr * min_frac for lr in self.base_lrs]
        self._step    = 0

    def step(self):
        t = self._step / max(1, self.total)
        f = 0.5 * (1.0 + math.cos(math.pi * t))
        for g, base, lo in zip(self.opt.param_groups, self.base_lrs, self.min_lrs):
            g['lr'] = lo + (base - lo) * f
        self._step += 1

    def reset(self, total_steps):
        self.total = total_steps; self._step = 0
        self.base_lrs = [g['lr'] for g in self.opt.param_groups]
        self.min_lrs  = [lr * 0.01 for lr in self.base_lrs]

    @property
    def lr(self): return self.opt.param_groups[0]['lr']


# ============================================================
# 11. EMA
# ============================================================

class EMA:
    def __init__(self, model, decay=0.9995):
        self.decay  = decay
        self.shadow = {n: p.data.float().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n] = (self.decay * self.shadow[n]
                                  + (1 - self.decay) * p.data.float())

    def apply(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.data.clone()
                p.data.copy_(self.shadow[n].to(p.dtype))

    def restore(self, model):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup.clear()


# ============================================================
# 12. CHECKPOINT MANAGER
# ============================================================

class CheckpointManager:
    def __init__(self, k, directory):
        self.k = k; self.dir = directory; self.heap = []
        os.makedirs(directory, exist_ok=True)

    def save(self, model, epoch, iou):
        path = os.path.join(self.dir, f'ep{epoch:02d}_iou{iou:.4f}.pth')
        torch.save({'epoch': epoch, 'state': model.state_dict(), 'iou': iou}, path)
        heapq.heappush(self.heap, (iou, path))
        if len(self.heap) > self.k:
            _, drop = heapq.heappop(self.heap)
            if os.path.exists(drop): os.remove(drop)

    @property
    def best_iou(self):   return max((v for v,_ in self.heap), default=0.0)
    @property
    def best_paths(self): return [p for _,p in sorted(self.heap, reverse=True)]


# ============================================================
# 13. METRICS
# ============================================================

@torch.no_grad()
def calc_miou(logits, targets, n_cls, ignore=255):
    p = logits.argmax(1).view(-1); t = targets.view(-1)
    m = t != ignore; p, t = p[m], t[m]
    ious = []
    for c in range(n_cls):
        inter = ((p==c)&(t==c)).sum().float()
        union = ((p==c)|(t==c)).sum().float()
        if union > 0: ious.append((inter/union).item())
    return float(np.mean(ious)) if ious else 0.0

@torch.no_grad()
def calc_per_class(logits, targets, n_cls, ignore=255):
    p = logits.argmax(1).view(-1); t = targets.view(-1)
    m = t != ignore; p, t = p[m], t[m]
    out = []
    for c in range(n_cls):
        inter = ((p==c)&(t==c)).sum().float()
        union = ((p==c)|(t==c)).sum().float()
        out.append((inter/union).item() if union > 0 else float('nan'))
    return out


# ============================================================
# 14. FAST EVAL (single-scale, used every epoch)
# ============================================================

@torch.no_grad()
def fast_eval(model, backbone, loader, cfg, frozen):
    model.eval(); backbone.eval()
    H, W = cfg.IMG_H, cfg.IMG_W
    th, tw = H//14, W//14
    all_iou = []
    for imgs, masks in loader:
        imgs  = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        masks = masks.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE):
            if frozen:
                with torch.no_grad():
                    feats = backbone.get_intermediate_layers(
                        imgs, cfg.DINO_LAYERS, return_class_token=False)
            else:
                feats = backbone.get_intermediate_layers(
                    imgs, cfg.DINO_LAYERS, return_class_token=False)
            logits = model(list(feats), th, tw, (H, W))
        all_iou.append(calc_miou(logits.float(), masks, cfg.N_CLASSES, cfg.IGNORE_IDX))
    model.train()
    return float(np.mean(all_iou))


# ============================================================
# 15. TTA EVAL (6-view, only at the end)
# ============================================================

@torch.no_grad()
def tta_eval(model, backbone, loader, cfg, scales=(0.75, 1.0, 1.25)):
    model.eval(); backbone.eval()
    H, W = cfg.IMG_H, cfg.IMG_W
    all_iou, all_pc = [], []
    for imgs, masks in tqdm(loader, desc='  TTA eval', leave=False, ncols=60):
        imgs  = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        accum = None
        for s in scales:
            h = max(14, int(H*s//14)*14)
            w = max(14, int(W*s//14)*14)
            th, tw = h//14, w//14
            for flip in (False, True):
                x = imgs
                if s != 1.0:
                    x = F.interpolate(x, (h,w), mode='bilinear', align_corners=False)
                if flip:
                    x = torch.flip(x, dims=[3])
                x = x.to(memory_format=torch.channels_last)
                with torch.autocast(device_type='cuda', dtype=AMP_DTYPE):
                    feats  = backbone.get_intermediate_layers(
                        x, cfg.DINO_LAYERS, return_class_token=False)
                    logits = model(list(feats), th, tw, (H, W))
                probs = F.softmax(logits.float(), dim=1)
                if flip: probs = torch.flip(probs, dims=[3])
                accum = probs if accum is None else accum + probs
        final = accum / (len(scales) * 2)
        all_iou.append(calc_miou(final, masks, cfg.N_CLASSES, cfg.IGNORE_IDX))
        all_pc.append(calc_per_class(final, masks, cfg.N_CLASSES, cfg.IGNORE_IDX))
    model.train()
    return (float(np.mean(all_iou)),
            np.nanmean(np.array(all_pc, np.float32), axis=0))


# ============================================================
# 16. ENSEMBLE EVAL
# ============================================================

@torch.no_grad()
def ensemble_eval(paths, backbone, loader, cfg, embed_dim):
    models = []
    for p in paths:
        m  = Decoder(embed_dim, len(cfg.DINO_LAYERS),
                     cfg.N_CLASSES, cfg.DECODER_DIM).to(DEVICE)
        sd = torch.load(p, map_location=DEVICE)['state']
        sd = {k.replace('_orig_mod.',''): v for k,v in sd.items()}
        m.load_state_dict(sd, strict=False); m.eval(); models.append(m)
    backbone.eval()
    H, W = cfg.IMG_H, cfg.IMG_W; th, tw = H//14, W//14
    all_iou = []
    for imgs, masks in tqdm(loader, desc='  Ensemble', leave=False, ncols=60):
        imgs  = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        masks = masks.to(DEVICE, non_blocking=True)
        accum = None
        for m in models:
            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE):
                feats  = backbone.get_intermediate_layers(
                    imgs, cfg.DINO_LAYERS, return_class_token=False)
                logits = m(list(feats), th, tw, (H, W))
            probs = F.softmax(logits.float(), dim=1)
            accum = probs if accum is None else accum + probs
        all_iou.append(
            calc_miou(accum/len(models), masks, cfg.N_CLASSES, cfg.IGNORE_IDX))
    return float(np.mean(all_iou))


# ============================================================
# 17. SAVE OUTPUTS
# ============================================================

def save_outputs(history, pc_iou, best_iou, ensemble_iou, tta_iou, cfg):
    E = list(range(1, len(history['val'])+1))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle('10-Epoch Hackathon Results', fontsize=13, fontweight='bold')

    axs[0].plot(E, history['loss'], 'b-o', ms=5, lw=2)
    axs[0].axvline(x=cfg.FREEZE_EPOCHS+0.5, color='red', ls='--',
                   alpha=0.6, label='unfreeze')
    axs[0].set_title('Train Loss'); axs[0].grid(alpha=0.3); axs[0].legend()

    axs[1].plot(E, history['val'], 'r-o', ms=5, lw=2, label='Val mIoU')
    axs[1].axhline(tta_iou,      color='blue',   ls='--', lw=1.5,
                   label=f'TTA {tta_iou:.3f}')
    axs[1].axhline(ensemble_iou, color='purple', ls='--', lw=1.5,
                   label=f'Ensemble {ensemble_iou:.3f}')
    axs[1].axvline(x=cfg.FREEZE_EPOCHS+0.5, color='red', ls='--', alpha=0.6)
    axs[1].set_title('mIoU'); axs[1].set_ylim(0,1)
    axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)

    vals = [0.0 if np.isnan(v) else v for v in pc_iou]
    cols = ['#e74c3c' if v<0.3 else '#f39c12' if v<0.5 else '#2ecc71' for v in vals]
    bars = axs[2].bar(range(cfg.N_CLASSES), vals, color=cols, edgecolor='k', lw=0.5)
    axs[2].set_xticks(range(cfg.N_CLASSES))
    axs[2].set_xticklabels(CLASS_NAMES, rotation=38, ha='right', fontsize=7.5)
    axs[2].set_title('Per-Class IoU'); axs[2].set_ylim(0,1); axs[2].grid(alpha=0.3, axis='y')
    for bar, v in zip(bars, vals):
        axs[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    out = os.path.join(cfg.OUT_DIR, 'results.png')
    plt.savefig(out, dpi=130, bbox_inches='tight')
    plt.close()

    rpt = os.path.join(cfg.OUT_DIR, 'report.txt')
    with open(rpt, 'w') as f:
        f.write("10-EPOCH HACKATHON RESULTS\n" + "="*44 + "\n\n")
        f.write(f"Best Val IoU (fast eval, EMA):   {best_iou:.4f}\n")
        f.write(f"Best Val IoU (TTA 3sx2f):         {tta_iou:.4f}\n")
        f.write(f"Best Val IoU (top-{cfg.TOP_K} ensemble): {ensemble_iou:.4f}\n\n")
        f.write("Per-Class IoU:\n")
        for name, v in zip(CLASS_NAMES, pc_iou):
            bar  = 'X' * int((0 if np.isnan(v) else v)*25)
            flag = ' <- WEAK' if not np.isnan(v) and v < 0.3 else ''
            f.write(f"  {name:<16} {v:6.4f}  {bar}{flag}\n")
        f.write("\nEpoch Log:\n")
        for i in range(len(E)):
            f.write(f"  ep{E[i]:02d} | loss={history['loss'][i]:.4f} "
                    f"val={history['val'][i]:.4f}\n")
    print(f"  Plot  -> {out}")
    print(f"  Report -> {rpt}")


# ============================================================
# 18. MAIN
# ============================================================

def main():
    cfg = Config()
    setup(cfg)
    t0  = time.time()
    H, W = cfg.IMG_H, cfg.IMG_W
    th, tw = H//14, W//14

    print(f"  Resolution : {H}x{W} ({th}x{tw} patch grid)")
    print(f"  Plan       : FROZEN epochs 1-{cfg.FREEZE_EPOCHS} (fast) "
          f"-> UNFREEZE last {cfg.UNFREEZE_BLOCKS} blocks epochs "
          f"{cfg.FREEZE_EPOCHS+1}-10\n")

    # -- 1. Backbone -------------------------------------------------
    print("[1/6] Loading DINOv2 backbone ...")
    backbone = torch.hub.load('facebookresearch/dinov2',
                              f'dinov2_{cfg.BACKBONE}', pretrained=True)
    backbone = backbone.to(DEVICE).to(memory_format=torch.channels_last)
    for p in backbone.parameters():
        p.requires_grad_(False)   # start frozen

    with torch.no_grad():
        dummy     = torch.zeros(1, 3, H, W, device=DEVICE)
        probe     = backbone.get_intermediate_layers(
            dummy, cfg.DINO_LAYERS, return_class_token=False)
        embed_dim = probe[0].shape[2]
    print(f"   embed_dim={embed_dim} | "
          f"backbone_params={sum(p.numel() for p in backbone.parameters()):,}")

    # -- 2. Decoder --------------------------------------------------
    print(f"\n[2/6] Building decoder ...")
    model = Decoder(embed_dim, len(cfg.DINO_LAYERS),
                    cfg.N_CLASSES, cfg.DECODER_DIM
                    ).to(DEVICE).to(memory_format=torch.channels_last)

    if cfg.COMPILE:
        print(f"   torch.compile({cfg.COMPILE_MODE}) ...")
        model    = torch.compile(model,    mode=cfg.COMPILE_MODE, fullgraph=False)
        backbone = torch.compile(backbone, mode=cfg.COMPILE_MODE, fullgraph=False)

    print(f"   head_params={sum(p.numel() for p in model.parameters()):,}")

    # -- 3. Data + loss ----------------------------------------------
    print(f"\n[3/6] Setting up data and loss ...")
    train_ds = SegDataset(cfg.TRAIN_DIR, transform=get_train_aug(H, W, cfg.IGNORE_IDX))
    val_ds   = SegDataset(cfg.VAL_DIR,   transform=get_val_aug(H, W))

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
                               num_workers=cfg.NUM_WORKERS, pin_memory=True,
                               drop_last=True, persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                               num_workers=cfg.NUM_WORKERS, pin_memory=True,
                               persistent_workers=True)

    print(f"   Train: {len(train_ds)} images | "
          f"{len(train_loader)} batches/epoch (bs={cfg.BATCH_SIZE})")
    print(f"   Val  : {len(val_ds)} images")

    cw        = get_class_weights(cfg.TRAIN_DIR, cfg.N_CLASSES,
                                   max_scan=300, device=DEVICE)
    criterion = WinLoss(cfg, cw)
    ema       = EMA(model, decay=cfg.EMA_DECAY)
    ckpt_mgr  = CheckpointManager(cfg.TOP_K, cfg.CKPT_DIR)

    # -- 4. Optimizer + scheduler ------------------------------------
    optimizer = make_optimizer(model, backbone, cfg, backbone_frozen=True)
    scheduler = CosineScheduler(optimizer, cfg.EPOCHS * len(train_loader))

    history  = defaultdict(list)
    best_iou = 0.0
    final_pc = [0.0] * cfg.N_CLASSES
    frozen   = True

    # -- 5. TRAINING LOOP (10 epochs) --------------------------------
    print(f"\n[4/6] TRAINING — exactly 10 epochs")
    print(f"      Epochs 01-{cfg.FREEZE_EPOCHS:02d}: FROZEN   ~7s/ep  (head only)")
    print(f"      Epochs {cfg.FREEZE_EPOCHS+1:02d}-10: UNFROZEN ~20s/ep (head + "
          f"{cfg.UNFREEZE_BLOCKS} backbone blocks)")
    print("="*52)

    for epoch in range(cfg.EPOCHS):
        ep = epoch + 1   # 1-indexed display

        # Unfreeze backbone at FREEZE_EPOCHS+1
        if epoch == cfg.FREEZE_EPOCHS and frozen:
            frozen = False
            print(f"\n  >> Epoch {ep}: unfreezing last {cfg.UNFREEZE_BLOCKS} blocks ...")
            n_blks = len(backbone.blocks)
            for i in range(n_blks - cfg.UNFREEZE_BLOCKS, n_blks):
                for p in backbone.blocks[i].parameters():
                    p.requires_grad_(True)
            if hasattr(backbone, 'norm'):
                for p in backbone.norm.parameters():
                    p.requires_grad_(True)
            optimizer = make_optimizer(model, backbone, cfg, backbone_frozen=False)
            remaining = (cfg.EPOCHS - epoch) * len(train_loader)
            scheduler = CosineScheduler(optimizer, remaining)
            n_active  = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
            print(f"     {n_active:,} backbone params now trainable\n")

        # Train
        model.train()
        if frozen: backbone.eval()
        else:      backbone.train()

        ep_losses = []
        pbar = tqdm(train_loader,
                    desc=f"  EPOCH {ep:02d}/10 "
                         f"[{'frozen' if frozen else 'fine-tune'}]",
                    ncols=72, leave=False)

        for imgs, masks in pbar:
            imgs  = imgs.to(DEVICE,  non_blocking=True).to(memory_format=torch.channels_last)
            masks = masks.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE):
                if frozen:
                    with torch.no_grad():
                        feats = backbone.get_intermediate_layers(
                            imgs, cfg.DINO_LAYERS, return_class_token=False)
                else:
                    feats = backbone.get_intermediate_layers(
                        imgs, cfg.DINO_LAYERS, return_class_token=False)
                main, a1, a2 = model(list(feats), th, tw, (H, W))
                loss = criterion(main, a1, a2, masks)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in list(model.parameters()) + list(backbone.parameters())
                 if p.grad is not None], cfg.GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            ep_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.lr:.1e}")

        # Evaluate with EMA weights (fast, single-scale)
        ema.apply(model)
        val_iou = fast_eval(model, backbone, val_loader, cfg, frozen)
        ema.restore(model)

        ep_loss = float(np.mean(ep_losses))
        history['loss'].append(ep_loss)
        history['val'].append(val_iou)

        flag = ""
        if val_iou > best_iou:
            best_iou = val_iou; flag = "  BEST"
            ema.apply(model)
            ckpt_mgr.save(model, ep, val_iou)
            ema.restore(model)

        elapsed = time.time() - t0
        print(f"  EPOCH {ep:02d}/10  |  "
              f"loss={ep_loss:.4f}  val={val_iou:.4f}  "
              f"lr={scheduler.lr:.1e}  [{elapsed:.0f}s]{flag}")

    # -- 6. Final scoring --------------------------------------------
    print(f"\n[5/6] Final TTA evaluation ...")
    ema.apply(model)
    tta_iou, final_pc = tta_eval(model, backbone, val_loader, cfg)
    ema.restore(model)
    print(f"  TTA mIoU (3 scales x 2 flips): {tta_iou:.4f}")

    print(f"\n[6/6] Top-{cfg.TOP_K} checkpoint ensemble ...")
    ema.apply(model)
    ensemble_iou = ensemble_eval(
        ckpt_mgr.best_paths, backbone, val_loader, cfg, embed_dim)
    ema.restore(model)
    print(f"  Ensemble mIoU: {ensemble_iou:.4f}")

    save_outputs(history, final_pc, best_iou, ensemble_iou, tta_iou, cfg)

    elapsed = time.time() - t0
    print(f"\n{'='*52}")
    print(f"  FINAL RESULTS")
    print(f"{'='*52}")
    print(f"  Best Val IoU  (EMA, single-scale)  : {best_iou:.4f}")
    print(f"  Best Val IoU  (TTA 6-view)          : {tta_iou:.4f}")
    print(f"  Best Val IoU  (top-{cfg.TOP_K} ensemble)   : {ensemble_iou:.4f}")
    print(f"  Total time                          : {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"\n  Per-class IoU:")
    for name, v in zip(CLASS_NAMES, final_pc):
        bar  = 'X' * int((0.0 if np.isnan(v) else v) * 30)
        flag = '  <- WEAK' if not np.isnan(v) and v < 0.30 else ''
        print(f"    {name:<16} {v:.3f}  {bar}{flag}")
    print(f"\n  Checkpoints:")
    for p in ckpt_mgr.best_paths:
        print(f"    {p}")
    print(f"{'='*52}")


if __name__ == '__main__':
    main()