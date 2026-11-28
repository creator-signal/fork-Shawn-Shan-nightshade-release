import os
import logging
import math
from PIL import Image
import glob
import argparse
import pickle
import numpy as np
import torch
from opt import PoisonGeneration


def main(args):
    all_data_paths = sorted(glob.glob(os.path.join(args.directory, "*.p")))
    if not all_data_paths:
        raise SystemExit(f"No .p input files found in {args.directory}")
    if not torch.cuda.is_available():
        raise SystemExit("Poison generation requires CUDA and a CUDA-enabled PyTorch installation.")

    poison_generator = PoisonGeneration(
        target_concept=args.target_name,
        device="cuda",
        eps=args.eps,
        num_opt_steps=args.num_opt_steps,
        sd_steps=args.sd_steps,
        model=args.model,
    )
    os.makedirs(args.outdir, exist_ok=True)
    for idx, path in enumerate(all_data_paths):
        with open(path, "rb") as input_file:
            data = pickle.load(input_file)
        img = data["img"]
        img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        result = poison_generator.generate_one(img.convert("RGB"), args.target_name)
        with open(os.path.join(args.outdir, f"{idx}.p"), "wb") as output_file:
            pickle.dump({"text": data["text"], "img": np.array(result)}, output_file)
        logging.info("Wrote image %d/%d", idx + 1, len(all_data_paths))


def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--directory", required=True, help="Directory of trusted .p input files")
    parser.add_argument("-od", "--outdir", required=True, help="Output directory for generated pairs")
    parser.add_argument("-e", "--eps", type=float, default=0.04, help="Maximum perturbation strength")
    parser.add_argument("-t", "--target_name", default="cat", help="Target concept name")
    parser.add_argument("-n", "--num_opt_steps", type=int, default=500, help="Optimization steps")
    parser.add_argument("--sd_steps", type=int, default=50, help="Stable Diffusion inference steps")
    parser.add_argument("--model", help="Diffusers model repository or local directory")
    args = parser.parse_args(argv)
    if args.num_opt_steps < 1 or args.sd_steps < 1:
        parser.error("--num_opt_steps and --sd_steps must be positive")
    if not math.isfinite(args.eps) or args.eps < 0:
        parser.error("--eps must be finite and nonnegative")
    if os.path.normcase(os.path.realpath(args.directory)) == os.path.normcase(
        os.path.realpath(args.outdir)
    ):
        parser.error("--directory and --outdir must differ")
    return args


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(parse_arguments(None))
