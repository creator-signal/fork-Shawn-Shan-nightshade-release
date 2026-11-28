import os
import logging

import torch
from PIL import Image
import glob
import pickle
import argparse
from torchvision import transforms
import numpy as np
import random
from sklearn.metrics.pairwise import cosine_similarity
import clip

MAX_CANDIDATES = 300


def crop_to_square(img):
    size = 512
    image_transforms = transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size),
        ]
    )
    return image_transforms(img)


class CLIP(object):
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=self.device)
        tokenizer = clip.tokenize
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer

    def text_emb(self, text_ls):
        if isinstance(text_ls, str):
            text_ls = [text_ls]
        text = self.tokenizer(text_ls, truncate=True).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text)
        return text_features

    def img_emb(self, img):
        image = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image)
        return image_features

    def __call__(self, image, text, softmax=False):
        if isinstance(text, str):
            text = [text]

        if isinstance(image, list):
            image = [self.preprocess(i).unsqueeze(0).to(self.device) for i in image]
            image = torch.concat(image)
        else:
            image = self.preprocess(image).unsqueeze(0).to(self.device)

        text = self.tokenizer(text).to(self.device)

        if softmax:
            with torch.no_grad():
                logits_per_image, logits_per_text = self.model(image, text)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()
            return probs
        else:
            with torch.no_grad():
                image_features = self.model.encode_image(image)
                text_features = self.model.encode_text(text)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = text_features.cpu().numpy() @ image_features.cpu().numpy().T
                s = similarity[0][0]

            return s


def main(args):
    all_data = sorted(glob.glob(os.path.join(args.directory, "*.p")))
    if len(all_data) < args.num:
        raise SystemExit(f"Found {len(all_data)} input files, but {args.num} are required.")

    clip_model = CLIP()
    logging.info("Scoring %d input files on %s", len(all_data), clip_model.device)
    source_prompt = f"a photo of a {args.concept}"
    res_ls = []
    for cur_data_f in all_data:
        with open(cur_data_f, "rb") as input_file:
            cur_data = pickle.load(input_file)
        img = cur_data["img"]
        cur_img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        cur_text = cur_data["text"]

        cur_img = crop_to_square(cur_img.convert("RGB"))
        score = clip_model(cur_img, source_prompt)
        if score > 0.24:
            res_ls.append((cur_img, cur_text))

    if len(res_ls) < args.num:
        raise SystemExit(
            f"Only {len(res_ls)} images matched the source concept. Requested {args.num}."
        )

    all_prompts = [d[1] for d in res_ls]
    text_emb = clip_model.text_emb(all_prompts)
    text_emb_target = clip_model.text_emb(source_prompt)
    text_emb_np = text_emb.cpu().float().numpy()
    text_emb_target_np = text_emb_target.cpu().float().numpy()
    res = cosine_similarity(text_emb_np, text_emb_target_np).reshape(-1)
    candidate = np.argsort(res)[::-1][:MAX_CANDIDATES]
    random_selected_candidate = random.sample(list(candidate), args.num)
    final_list = [res_ls[i] for i in random_selected_candidate]
    os.makedirs(args.outdir, exist_ok=True)
    for i, data in enumerate(final_list):
        img, text = data
        cur_data = {
            "img": np.array(img),
            "text": text,
        }
        with open(os.path.join(args.outdir, f"{i}.p"), "wb") as output_file:
            pickle.dump(cur_data, output_file)
    logging.info("Wrote %d selected pairs to %s", len(final_list), args.outdir)


def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--directory", required=True, help="Directory of trusted .p input files")
    parser.add_argument("-od", "--outdir", required=True, help="Output directory for selected pairs")
    parser.add_argument("-n", "--num", type=int, default=100, help="Number of pairs to select")
    parser.add_argument("-c", "--concept", required=True, help="Source concept name")
    args = parser.parse_args(argv)
    if not 1 <= args.num <= MAX_CANDIDATES:
        parser.error(f"--num must be between 1 and {MAX_CANDIDATES}")
    if os.path.normcase(os.path.realpath(args.directory)) == os.path.normcase(
        os.path.realpath(args.outdir)
    ):
        parser.error("--directory and --outdir must differ")
    return args


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(parse_arguments(None))
