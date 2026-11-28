"""Experimental VAE reconstruction diagnostic adapted from the AntiShade fork."""

import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from PIL import Image
from torchvision import transforms

from opt import DEFAULT_MODEL, DEFAULT_MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description="Measure Stable Diffusion VAE reconstruction error.")
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Diffusers model repository or directory")
    parser.add_argument("--reconstruct", type=Path, help="Save the 512 by 512 reconstruction")
    args = parser.parse_args()
    if args.reconstruct and args.reconstruct.resolve() == args.image.resolve():
        parser.error("The reconstruction path must differ from the input image.")

    preprocess = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(512),
        transforms.ToTensor(),
    ])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with Image.open(args.image) as image:
        source = preprocess(image.convert("RGB")).unsqueeze(0).to(device) * 2 - 1

    revision = DEFAULT_MODEL_REVISION if args.model == DEFAULT_MODEL else None
    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", revision=revision, use_safetensors=True,
    ).to(device)
    vae.eval()
    with torch.inference_mode():
        latent = vae.encode(source).latent_dist.mean
        reconstructed = vae.decode(latent).sample
        mse = (source - reconstructed).square().mean().item()

    print(f"VAE reconstruction MSE: {mse:.6f}")
    if args.reconstruct:
        pixels = ((reconstructed[0].cpu() + 1) / 2).clamp(0, 1)
        transforms.ToPILImage()(pixels).save(args.reconstruct)


if __name__ == "__main__":
    main()
