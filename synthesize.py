import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel
from tqdm.auto import tqdm

from lib.utils import get_device, set_seed, setup_logging
from lib.embeddings import build_token_merge_map, sample_labels, sample_labels_with_diversity


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images from a LoRA-tuned diffusion model.")
    parser.add_argument("--pretrained_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--unet_lora_path", type=str, default="checkpoint/lora/unet_lora")
    parser.add_argument("--text_encoder_lora_path", type=str, default="")
    parser.add_argument("--learned_embeddings_path", type=str, default="checkpoint/lora/learned_bg_embeddings.pt")
    parser.add_argument("--labels_path", type=str, default="data/Original/labels.jsonl")
    parser.add_argument("--mode", type=str, default="trainset", choices=["trainset", "valset"])
    parser.add_argument("--num_images_per_class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--label_selection_method", type=str, default="uniform",
                        choices=["uniform", "inverse_density", "proportional"])
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--diversity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--similarity_multiplier", type=float, default=4.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


MODE_DEFAULTS = {
    "trainset": {"num_images_per_class": 602, "seed": 40, "output_dir": "data/generated/train"},
    "valset": {"num_images_per_class": 1200, "seed": 100, "output_dir": "data/generated/val"},
}


def load_learned_embeddings(pipeline, learned_embeddings_path):
    if not learned_embeddings_path or not os.path.exists(learned_embeddings_path):
        return
    payload = torch.load(learned_embeddings_path, map_location="cpu")
    tokens = payload["tokens"]
    embeddings = payload["embeddings"]
    tokenizer = pipeline.tokenizer
    text_encoder = pipeline.text_encoder
    tokenizer.add_tokens(tokens)
    text_encoder.resize_token_embeddings(len(tokenizer))
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    with torch.no_grad():
        emb_layer = text_encoder.get_input_embeddings()
        for i, token_id in enumerate(token_ids):
            emb_layer.weight[token_id] = embeddings[i].to(emb_layer.weight.device, dtype=emb_layer.weight.dtype)


def parse_labels(labels_path):
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels file not found: {labels_path}")
    distributions = defaultdict(lambda: defaultdict(int))
    with open(labels_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            fine_label = entry["text"]
            main_class = fine_label.split()[0] if fine_label.split() else fine_label
            distributions[main_class][fine_label] += 1
    return distributions


def maybe_dir(path):
    if path and path.endswith(".safetensors"):
        return os.path.dirname(path)
    return path


def main():
    args = parse_args()
    setup_logging(args.verbose)
    defaults = MODE_DEFAULTS[args.mode]
    num_images = args.num_images_per_class if args.num_images_per_class is not None else defaults["num_images_per_class"]
    seed = args.seed if args.seed is not None else defaults["seed"]
    output_dir = Path(args.output_dir or defaults["output_dir"])
    set_seed(seed)
    device = get_device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    class_distributions = parse_labels(args.labels_path)
    pipeline = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model,
        torch_dtype=dtype,
        safety_checker=None,
    )

    unet_lora_path = maybe_dir(args.unet_lora_path)
    text_encoder_lora_path = maybe_dir(args.text_encoder_lora_path)
    if unet_lora_path and os.path.exists(unet_lora_path):
        pipeline.unet = PeftModel.from_pretrained(pipeline.unet, unet_lora_path)
        pipeline.unet = pipeline.unet.merge_and_unload()
    if text_encoder_lora_path and os.path.exists(text_encoder_lora_path):
        pipeline.text_encoder = PeftModel.from_pretrained(pipeline.text_encoder, text_encoder_lora_path)
        pipeline.text_encoder = pipeline.text_encoder.merge_and_unload()
    if args.learned_embeddings_path:
        load_learned_embeddings(pipeline, args.learned_embeddings_path)

    token_to_group = {}
    if args.diversity:
        if not args.learned_embeddings_path or not os.path.exists(args.learned_embeddings_path):
            raise FileNotFoundError("diversity requires --learned_embeddings_path")
        token_to_group, _, _, _ = build_token_merge_map(args.learned_embeddings_path, args.similarity_multiplier)

    pipeline = pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)

    generation_tasks = {}
    for main_class, subclasses in class_distributions.items():
        if args.diversity:
            sampled_labels, _ = sample_labels_with_diversity(
                subclasses, num_images, args.label_selection_method, token_to_group
            )
        else:
            sampled_labels = sample_labels(subclasses, num_images, args.label_selection_method)
        generation_tasks[main_class] = {
            "prompts": [f"a photo of {label}" for label in sampled_labels],
            "labels": sampled_labels,
        }
        (output_dir / main_class).mkdir(parents=True, exist_ok=True)

    for i, (main_class, task) in enumerate(tqdm(generation_tasks.items(), desc="classes")):
        prompts = task["prompts"]
        labels = task["labels"]
        class_out_dir = output_dir / main_class
        label_counters = defaultdict(int)
        for j in range(0, len(prompts), args.batch_size):
            batch_prompts = prompts[j : j + args.batch_size]
            batch_labels = labels[j : j + args.batch_size]
            with torch.no_grad():
                images = pipeline(
                    prompt=batch_prompts,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    generator=torch.Generator(device=device).manual_seed(seed + i * 1000 + j),
                ).images
            for img, label in zip(images, batch_labels):
                count = label_counters[label]
                safe_label = label.replace(" ", "_").replace("<", "").replace(">", "")
                img.save(class_out_dir / f"{safe_label}_{count:03d}.jpg")
                label_counters[label] += 1


if __name__ == "__main__":
    main()
