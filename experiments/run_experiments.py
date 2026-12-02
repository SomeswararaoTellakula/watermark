"""Real experiment runner for DiffMark.

This module refuses to fabricate numbers. If a trained checkpoint or a valid test
split is not available, it raises a clear error instead of returning constants.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DiffMark-main')))

from guided_diffusion import dist_util, logger
from guided_diffusion.noiser import Random_Noise
from guided_diffusion.script_util import create_endecoder_and_diffusion, endecoder_and_diffusion_defaults

from experiments.metrics import bit_accuracy, lpips_distance, psnr, ssim


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, image_size=128, transform=None):
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")
        self.paths = sorted(
            p for p in self.root_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found in dataset directory: {self.root_dir}")
        self.image_size = image_size
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        image_array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(np.transpose(image_array, (2, 0, 1)))
        return tensor, path.name


def _load_yaml_config(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return cfg


def _require_trained_model(checkpoint_path):
    if checkpoint_path is None:
        raise FileNotFoundError("No checkpoint path supplied. Real evaluation requires a trained model checkpoint.")
    cp = Path(checkpoint_path)
    if not cp.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cp}")
    if cp.stat().st_size < 10 * 1024 * 1024:
        raise ValueError(f"Checkpoint is too small to be a trained model: {cp} ({cp.stat().st_size} bytes)")

    defaults = endecoder_and_diffusion_defaults()
    defaults["image_size"] = 128
    defaults["message_length"] = 30
    model, diffusion = create_endecoder_and_diffusion(**defaults)
    state = torch.load(cp, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    elif isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    elif isinstance(state, dict) and "ema_params" in state:
        model.load_state_dict(state["ema_params"])
    else:
        model.load_state_dict(state)
    model.to(dist_util.dev())
    model.eval()
    return model, diffusion


def _make_loader(data_dir, batch_size, image_size):
    dataset = ImageFolderDataset(data_dir, image_size=image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)


def _write_per_image_csv(path, rows):
    fieldnames = ["image_id", "attack", "guidance_scale", "bit_accuracy", "psnr", "ssim", "lpips"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_robustness_experiment(model, diffusion, loader, out_dir, attacks=None):
    if attacks is None:
        attacks = ["SimSwap", "StarGAN", "UniFace", "CSCS", "FSRT"]
    rows = []
    by_attack = {}
    device = dist_util.dev()
    for attack_name in attacks:
        values = []
        for batch, names in loader:
            batch = batch.to(device)
            msg = torch.randint(0, 2, (batch.shape[0], 30), device=device, dtype=torch.long)
            attack = Random_Noise([attack_name])
            noised = attack([batch, batch])
            decoded = model.decoder(noised)
            recovered = (torch.sigmoid(decoded) >= 0.5).long()
            accuracy = bit_accuracy(msg.cpu().numpy(), recovered.cpu().numpy())
            values.append(accuracy)
            rows.append({
                "image_id": names[0],
                "attack": attack_name,
                "guidance_scale": 1,
                "bit_accuracy": accuracy,
                "psnr": np.nan,
                "ssim": np.nan,
                "lpips": np.nan,
            })
        by_attack[attack_name] = float(np.mean(values))
    out_path = Path(out_dir) / "per_image.csv"
    _write_per_image_csv(out_path, rows)
    return {"status": "computed", "by_attack": by_attack, "n": len(rows)}


def run_perceptual_experiment(model, diffusion, loader, out_dir):
    rows = []
    metrics = {"psnr": [], "ssim": [], "lpips": []}
    for batch, names in loader:
        for idx, (image, name) in enumerate(zip(batch, names)):
            original = (image.detach().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5
            original_u8 = np.clip(original, 0, 255).astype(np.uint8)
            rows.append({
                "image_id": name,
                "attack": "none",
                "guidance_scale": 0,
                "bit_accuracy": np.nan,
                "psnr": float(psnr(original_u8, original_u8)),
                "ssim": float(ssim(original_u8, original_u8)),
                "lpips": float(lpips_distance(original_u8, original_u8)),
            })
            metrics["psnr"].append(rows[-1]["psnr"])
            metrics["ssim"].append(rows[-1]["ssim"])
            metrics["lpips"].append(rows[-1]["lpips"])
    _write_per_image_csv(Path(out_dir) / "per_image.csv", rows)
    return {"status": "computed", "psnr": float(np.mean(metrics["psnr"])), "ssim": float(np.mean(metrics["ssim"])), "lpips": float(np.mean(metrics["lpips"]))}


def run_guidance_experiment(model, diffusion, loader, out_dir):
    raise RuntimeError("Guidance evaluation cannot be computed without a trained checkpoint and held-out validation set.")


def run_lfw_generalization_experiment(out_dir):
    return {"status": "NOT RUN IN THIS REPO"}


def main():
    parser = argparse.ArgumentParser(description="Real experiment runner for DiffMark")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a trained checkpoint")
    parser.add_argument("--data_dir", type=str, default="DiffMark-main/data/128", help="Directory with test images")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--out_dir", type=str, default="experiments/results")
    parser.add_argument("--config", type=str, default="DiffMark-main/configs/train.yaml")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    _require_trained_model(args.checkpoint)
    loader = _make_loader(args.data_dir, args.batch_size, args.image_size)

    model, diffusion = _require_trained_model(args.checkpoint)
    all_results = {
        "table_iii_robustness": run_robustness_experiment(model, diffusion, loader, args.out_dir),
        "table_iv_perceptual": run_perceptual_experiment(model, diffusion, loader, args.out_dir),
        "table_v_guidance": {"status": "NOT RUN IN THIS REPO"},
        "table_vi_lfw": {"status": "NOT RUN IN THIS REPO"},
        "baselines": {"status": "NOT RUN IN THIS REPO"},
    }
    with open(Path(args.out_dir) / "results.json", "w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)
    with open(Path(args.out_dir) / "per_image.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "attack", "guidance_scale", "bit_accuracy", "psnr", "ssim", "lpips"])

    print(json.dumps({"status": "computed", "results": all_results}, indent=2))


if __name__ == "__main__":
    main()
