#!/usr/bin/env python3
"""Adapt SignRep to the L1 videos by continuing its pretraining objective.

Objective (Wong et al. 2025): from 16-frame clips with 80 % of the patches masked,
regress the sign priors of each frame (smooth L1, missing values masked), predict
hand activity, plus variance / covariance regularisation on z_avg (`features`), with the loss weights of
the paper's Table 9. Targets are z-scored with prior_stats instead of the paper's scale
factors psi. The adversarial style loss is not used.

Model: backbone, fc, the temporal upsampler of the sign decoder and the activity head
come from the base checkpoint; the prior projections are new (our MediaPipe priors,
see signrep_priors.py). During the first --head-only-steps steps only the new and
decoder layers are trained, so the random heads do not disturb the backbone.

Augmentations (paper, cheap CPU versions): random resized crop, colour jitter and
colour-temperature shift, blur, grayscale. Data: videos from signrep_prep_l1.py (256x256), poses from signrep_pose_l1.py,
statistics from signrep_priors.py. Train = videos in --train-list, val = all others.
Validation runs without masking or augmentation (as at feature extraction); the best
checkpoint is selected on the validation prior loss.

Run folder: config.json, log.csv, best.pt, last.pt (resumed automatically).
best.pt / last.pt hold {"model": state_dict}, loadable by signrep_video_extract_features.py.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF

SIGNREP_REPO = os.environ.get("SIGNREP_REPO", "/hpchome/baptiste26/my_code/SignRep")
if SIGNREP_REPO not in sys.path:
    sys.path.insert(0, SIGNREP_REPO)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.final_models.FINAL_hiera_latent_model_head_v25_active import Model  # noqa: E402
import signrep_priors as sp  # noqa: E402

WEIGHTS = os.environ.get("SIGNREP_WEIGHTS", "/hpchome/baptiste26/models_weights/signrep/signrep_base.pt")
CLIP_LEN = 16
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRIOR_DIMS = {"hand_kpt": 2 * 21 * 3, "hand_angle": 2 * 19 * 2, "hand_dist": 2 * 5 * 11 * 3,
              "body_kpt": 17 * 3, "body_angle": 6 * 2, "inter_dist": 12 * 22 * 2}
# Paper Table 9: angles 10, keypoints 10, distances 20, per hand. Our hand priors average
# both hands, so their weight is doubled to keep the same total as left + right.
PRIOR_W = {"hand_kpt": 20.0, "hand_angle": 20.0, "hand_dist": 40.0,
           "body_kpt": 10.0, "body_angle": 10.0, "inter_dist": 20.0}


def model_params():
    return {
        "ckpt_dir": None,
        "backbone_params": {"drop_path_rate": 0.1, "num_cls_tokens": 0},
        "out_dim": 768,
        "mask_ratio": 0.0,
        "init_weights": False,
        "cls_head_name": "models.head_models.dict_head_v6_FINAL_thoughtful",
        "cls_head_params": {
            "latents_params": {"hidden_dim": 512, "out_dim": 384},
            "total_frames": CLIP_LEN,
            "projection_params": {k: {"hidden_dim": None, "output_dim": d}
                                  for k, d in PRIOR_DIMS.items()},
        },
    }


def build_model(weights):
    model = Model(**model_params())
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in ckpt.get("model", ckpt).items()}
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in keep and k.startswith(("backbone.", "fc."))]
    if missing:
        raise RuntimeError(f"backbone/fc tensors missing from {weights}: {missing[:5]}")
    model.load_state_dict(keep, strict=False)
    new = sorted({k.split(".")[2] for k in own if k not in keep})
    print(f"[model] loaded {len(keep)} tensors from {weights}; new: {new}")
    return model


# ---------------------------------------------------------------- data

def read_clip(container, start, fps=25.0):
    """16 consecutive frames starting at frame `start` -> (16, H, W, 3) uint8."""
    stream = container.streams.video[0]
    tb = float(stream.time_base)
    container.seek(int(start / fps / tb), stream=stream, backward=True, any_frame=False)
    frames = []
    for frame in container.decode(stream):
        i = int(round(frame.pts * tb * fps))
        if i < start:
            continue
        frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) == CLIP_LEN:
            break
    while len(frames) < CLIP_LEN:                 # end of video: repeat the last frame
        frames.append(frames[-1])
    return np.stack(frames)


class L1Clips(torch.utils.data.Dataset):
    """Item idx -> one clip. Training items are random clips drawn from a generator seeded
    by idx (reproducible, resumable); validation items are a fixed grid of clips."""

    def __init__(self, stems, args, stats, train):
        self.args, self.train = args, train
        self.stems = stems
        self.videos = [str(Path(args.video_dir) / f"{s}.mp4") for s in stems]
        self.poses, self.consts = [], []
        for s in stems:
            d = sp.load_pose(Path(args.pose_dir) / f"{s}.npz")
            self.poses.append(d)
            self.consts.append(sp.video_constants(d))
        self.n = np.array([int(d["n_frames"]) for d in self.poses])
        self.p = self.n / self.n.sum()
        self.mean = {k: stats[f"{k}_mean"].reshape(-1) for k in sp.PRIORS}
        self.std = {k: stats[f"{k}_std"].reshape(-1) for k in sp.PRIORS}
        if not train:
            k = args.val_clips_per_video
            self.items = [(v, int(s)) for v in range(len(stems))
                          for s in np.linspace(0, self.n[v] - CLIP_LEN, k)]
        self.containers = {}
        self.color = T.ColorJitter(0.3, 0.3, 0.3)        # no hue: very slow on CPU
        self.blur = T.GaussianBlur(5, sigma=(0.1, 1.5))

    def __len__(self):
        return self.args.steps * self.args.batch_size if self.train else len(self.items)

    def _container(self, v):
        if v not in self.containers:
            self.containers[v] = av.open(self.videos[v])
        return self.containers[v]

    def _augment(self, x, rng):
        """(T, 3, H, W) float in [0, 1]; same random parameters for every frame of the clip."""
        torch.manual_seed(int(rng.integers(2 ** 31)))
        i, j, h, w = T.RandomResizedCrop.get_params(x, scale=(0.7, 1.0), ratio=(0.9, 1.1))
        x = TF.resized_crop(x, i, j, h, w, [IMG_SIZE, IMG_SIZE], antialias=True)
        x = self.color(x)
        u = rng.uniform(-0.1, 0.1)                       # colour temperature (cheap Planckian-like jitter)
        x = x * torch.tensor([1 + u, 1.0, 1 - u]).view(1, 3, 1, 1)
        if rng.random() < 0.2:
            x = self.blur(x)
        if rng.random() < 0.1:
            x = TF.rgb_to_grayscale(x, num_output_channels=3)
        return x

    def __getitem__(self, idx):
        if self.train:
            rng = np.random.default_rng([self.args.seed, idx])
            v = int(rng.choice(len(self.stems), p=self.p))
            start = int(rng.integers(0, self.n[v] - CLIP_LEN + 1))
        else:
            rng = None
            v, start = self.items[idx]

        x = torch.from_numpy(read_clip(self._container(v), start)).permute(0, 3, 1, 2).float() / 255
        if self.train:
            x = self._augment(x, rng)
        else:
            x = TF.resize(x, [IMG_SIZE, IMG_SIZE], antialias=True)
        x = (x.clamp(0, 1) * 255).round().to(torch.uint8)          # (T, 3, 224, 224)

        pr = sp.compute_priors(self.poses[v], self.consts[v], start, start + CLIP_LEN)
        out = {"video": x, "activity": torch.from_numpy(sp.hand_activity(pr["wrist"]))}
        for k in sp.PRIORS:
            y = (pr[k].reshape(CLIP_LEN, -1) - self.mean[k]) / self.std[k]
            ok = np.isfinite(y)
            out[k] = torch.from_numpy(np.where(ok, y, 0).astype(np.float32))
            out[f"{k}_mask"] = torch.from_numpy(ok)
        return out


# ---------------------------------------------------------------- losses

def prior_losses(pred, batch):
    out = {}
    for k in sp.PRIORS:
        m = batch[f"{k}_mask"].float()
        l = F.smooth_l1_loss(pred[k].float(), batch[k], reduction="none")
        out[k] = (l * m).sum() / m.sum().clamp(min=1)
    return out


def var_cov(z):
    """Paper eq. 3-6: sum over dimensions of max(0, 1 - std), sum of squared off-diagonal covariances."""
    z = z.float()
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).sum()
    zc = z - z.mean(0)
    c = zc.T @ zc / len(z)
    cov = c.pow(2).sum() - c.diagonal().pow(2).sum()
    return var, cov


def compute_loss(model, batch, args, device):
    x = batch["video"].to(device, non_blocking=True).permute(0, 2, 1, 3, 4).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    x = (x - mean) / std
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "video"}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        y = model(x)
    losses = prior_losses(y["cls_head"], batch)
    losses["recon"] = sum(PRIOR_W[k] * losses[k] for k in sp.PRIORS)
    losses["act"] = F.binary_cross_entropy_with_logits(y["cls_active"].float(), batch["activity"])
    losses["act_acc"] = ((y["cls_active"] > 0).float() == batch["activity"]).float().mean()
    losses["var"], losses["cov"] = var_cov(y["features"])
    losses["total"] = (losses["recon"] + args.w_act * losses["act"]
                       + args.w_var * losses["var"] + args.w_cov * losses["cov"])
    return losses


# ---------------------------------------------------------------- optimisation

def param_groups(model, args):
    """AdamW groups with layer-wise lr decay; no weight decay on biases, norms, pos embeds."""
    n_blocks = len(model.backbone.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("backbone.blocks."):
            layer = int(name.split(".")[2]) + 1
        elif name.startswith("backbone."):
            layer = 0
        else:
            layer = n_blocks + 1
        no_wd = p.ndim == 1 or "pos_embed" in name
        key = (layer, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "names": [], "weight_decay": 0.0 if no_wd else args.wd,
                           "lr_scale": args.layer_decay ** (n_blocks + 1 - layer),
                           "backbone": name.startswith(("backbone.", "fc.")) or name.startswith("active_head")}
        groups[key]["params"].append(p)
        groups[key]["names"].append(name)
    return list(groups.values())


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def validate(model, loader, args, device):
    model.eval()
    sums, n = {}, 0
    for batch in loader:
        losses = compute_loss(model, batch, args, device)
        b = len(batch["video"])
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * b
        n += b
    model.train()
    return {k: v / n for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-dir", required=True, help="re-encoded videos (signrep_prep_l1.py)")
    p.add_argument("--pose-dir", required=True)
    p.add_argument("--stats", required=True, help="prior_stats.npz (train videos)")
    p.add_argument("--train-list", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--layer-decay", type=float, default=0.85)
    p.add_argument("--mask-ratio", type=float, default=0.8)
    p.add_argument("--head-only-steps", type=int, default=500)
    p.add_argument("--w-act", type=float, default=0.2)
    p.add_argument("--w-var", type=float, default=1.0)
    p.add_argument("--w-cov", type=float, default=0.004)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-clips-per-video", type=int, default=40)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps-this-job", type=int, default=None, help="stop early (testing)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    train_stems = Path(args.train_list).read_text().split()
    all_stems = sorted(f.stem for f in Path(args.pose_dir).glob("*.npz") if not f.name.endswith(".tmp.npz"))
    val_stems = [s for s in all_stems if s not in set(train_stems)]
    print(f"[data] train {len(train_stems)} videos, val {len(val_stems)} videos")
    stats = dict(np.load(args.stats))

    train_ds = L1Clips(train_stems, args, stats, train=True)
    val_ds = L1Clips(val_stems, args, stats, train=False)

    model = build_model(args.weights).to(device)
    model.mask_ratio = args.mask_ratio
    model.train()
    groups = param_groups(model, args)
    opt = torch.optim.AdamW([{k: v for k, v in g.items() if k != "names"} for g in groups],
                            lr=args.lr, betas=(0.9, 0.95))

    start, best = 0, float("inf")
    last_path, best_path, log_path = out_dir / "last.pt", out_dir / "best.pt", out_dir / "log.csv"
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start, best = ck["step"], ck["best"]
        print(f"[resume] from step {start}, best val_recon {best:.4f}")
    else:
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    def worker_init(_):
        torch.set_num_threads(1)                          # avoid thread oversubscription between workers

    sampler = range(start * args.batch_size, args.steps * args.batch_size)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                         num_workers=args.num_workers, pin_memory=True, worker_init_fn=worker_init,
                                         persistent_workers=args.num_workers > 0, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, worker_init_fn=worker_init,
                                             num_workers=args.num_workers, pin_memory=True)

    fields = ["step", "lr", "train_total", "train_recon", "train_act", "train_var", "train_cov",
              "val_recon", "val_act", "val_act_acc", "val_var", "val_cov"] + [f"val_{k}" for k in sp.PRIORS]
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    log = csv.DictWriter(log_f, fieldnames=fields)
    if new_log:
        log.writeheader()

    def save(path, step):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "best": best, "args": vars(args)}, path)

    if start == 0:                                 # reference point: base encoder, fresh heads
        val = validate(model, val_loader, args, device)
        print(f"[val] step 0 val_recon {val['recon']:.4f} var {val['var']:.4f} cov {val['cov']:.4f}", flush=True)

    run, t0, step = {}, time.time(), start
    for step, batch in enumerate(loader, start + 1):
        head_only = step <= args.head_only_steps
        lr = lr_at(step - 1, args)
        for g, src in zip(opt.param_groups, groups):
            g["lr"] = 0.0 if (head_only and src["backbone"]) else lr * src["lr_scale"]

        losses = compute_loss(model, batch, args, device)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k in ("total", "recon", "act", "var", "cov"):
            run[k] = run.get(k, 0.0) + losses[k].item()
        run["n"] = run.get("n", 0) + 1

        if step % args.log_every == 0:
            print(f"step {step} lr {lr:.2e} loss {run['total'] / run['n']:.4f} "
                  f"recon {run['recon'] / run['n']:.4f} {(time.time() - t0) / args.log_every:.2f} s/step"
                  + (" [head only]" if head_only else ""), flush=True)
            t0 = time.time()

        if step % args.val_every == 0 or step == args.steps:
            val = validate(model, val_loader, args, device)
            row = {"step": step, "lr": lr, **{f"train_{k}": run[k] / run["n"]
                                              for k in ("total", "recon", "act", "var", "cov")},
                   **{f"val_{k}": val[k] for k in ["recon", "act", "act_acc", "var", "cov", *sp.PRIORS]}}
            log.writerow(row)
            log_f.flush()
            run = {}
            if val["recon"] < best:
                best = val["recon"]
                torch.save({"model": model.state_dict(), "step": step, "val_recon": best}, best_path)
            save(last_path, step)
            print(f"[val] step {step} val_recon {val['recon']:.4f} act_acc {val['act_acc']:.3f} "
                  f"(best {best:.4f})", flush=True)

        if args.max_steps_this_job and step - start >= args.max_steps_this_job:
            save(last_path, step)
            print(f"[stop] step {step} (--max-steps-this-job)")
            break
    log_f.close()


if __name__ == "__main__":
    main()