# NIGHTSHADE

Creator Signal's fork of the [University of Chicago Nightshade research release](https://github.com/Shawn-Shan/nightshade-release).

:warning: If you plan to use Nightshade to protect your own copyrighted content, please use our MacOS/Windows prototype on our [webpage](https://nightshade.cs.uchicago.edu/downloads.html). For details on the differences, please checkout the FAQ below. 

### OVERVIEW

The repo contains code to generate Nightshade data for a source concept (e.g. "dog"). Specifically,

1) The code first identify an optimal set of clean image/text pairs from a pool of clean data from the source concept. This step is designed to find a good set of text prompts to use for the poison. We select data from LAION dataset in our experiments (details in Section 5.2 of the paper).
2) We optimize a perturbation on each of the selected candidate images.

### HOW TO

#### Step 1: Candidate Data Selection

We first extract a desired set of clean image/text pairs as the starting point of poison generation. Given a source concept (e.g. "dog"), you need to collect a large set (> 500) image/text pairs that contain the source concept (e.g. dog images with their corresponding text prompts). In the paper, we used images from LAION and ConceptualCaption dataset. If you do not have text prompts, you can use BLIP or similar techniques to generate the prompts or simply use "a photo of X" for the prompts.

Input and output pairs use the `.p` extension. Each file contains a dictionary with an image under `img` and its caption under `text`. The scripts accept NumPy arrays and legacy PIL images as input. They write NumPy arrays. Only load pickle files you trust, since unpickling can execute code. The upstream project provides [example data](https://mirror.cs.uchicago.edu/fawkes/files/resources/example-data.zip).

Run candidate selection with a separate output directory. CLIP uses CUDA when available and falls back to CPU.

```sh
python data_extraction.py --directory data/ --outdir selected_data/ --concept dog --num 100
```

#### Step 2: Poison Generation

Generation requires CUDA. It writes perturbed pairs to the output directory and logs progress to the console.

```sh
python gen_poison.py --directory selected_data/ --target_name cat --outdir output/
```

Use `--num_opt_steps` and `--sd_steps` to override the 500 optimization steps and 50 diffusion steps. The default weights come from the [Stable Diffusion 2.1 community mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1). Use `--model` to point to a compatible Diffusers repository or local directory containing safetensors weights.

#### Requirements

Use a virtual environment with Python 3.12 and Git. For generation, first install CUDA-enabled PyTorch and torchvision using the [PyTorch installer instructions](https://pytorch.org/get-started/locally/). Then install the project dependencies.

```sh
python -m pip install -r requirements.txt
```

### Experimental VAE reconstruction

The [AntiShade experiment](https://github.com/myschoolstory/antishade/commit/96df3081224dfda863e9e5cb745d48c58cc7b4ce) inspired a diagnostic that reports mean squared reconstruction error on a 512 × 512 center crop. The optional reconstruction can change image detail. A reconstruction score alone cannot establish whether an image was perturbed or whether a perturbation was removed.

```sh
python solution.py sample/image.png --reconstruct reconstruction.png
```

### Related experiments

- [Saffronrust's final-year project](https://github.com/saffronrust/fyp_nightshade/commit/1a3508ccf8f02b8d4761e71c5307778c93772ab7) used EveryDream2Trainer for its fine-tuning experiment.
- [LunarSphere's capstone](https://github.com/LunarSphere/nightshade-release/commit/76d2413874fe60ea857a7fec75dbcd32ef6d69e1) documented a LoRA experiment and future changes it proposed.
- [Silverspoon](https://github.com/condblock/Silverspoon/commit/ce0ce847f3382920ce78c80b2d9fbd6139054330) trained a separate image classifier. The commit changes its notebook default to ten epochs and requires that fork's dataset setup.

### FAQ

#### How does this code differ from the APP on the Nightshade website?
The goal of the code release is different from the Nightshade APP. This code base seeks to provide a reference, basic implementation for research experimentation whereas the APP is designed for people to nightshade their own images. As a result, there are two main differences. First, the Nightshade APP automatically extracts the source concept from a given image and selects a target concept for the image. This code base gives researchers the flexibility to select different poison target. Second, this code base uses Linf perturbation compared to LPIPS perturbation in the APP. Linf perturbation leads to more stable results but more visible perturbations.

#### How do I test Nightshade?
The easiest way to train the model is to use latent diffusion [source code](https://github.com/CompVis/stable-diffusion). We do not recommend using the Dreambooth/LORA finetuning code as it is designed for small-scale finetuning rather than full model training.

### Citation

```
@inproceedings{shan2024nightshade,
  title={Nightshade: Prompt-Specific Poisoning Attacks on Text-to-Image Generative Models},
  author={Shan, Shawn and Ding, Wenxin and Passananti, Josephine and Wu, Stanley and Zheng, Haitao and Zhao, Ben Y.},
  booktitle={IEEE Symposium on Security and Privacy},
  year={2024},
}
```

For any questions with the code, please email shawnshan@cs.uchicago.edu. 
