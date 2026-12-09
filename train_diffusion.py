import argparse
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed as accelerate_set_seed
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from lib.utils import setup_logging
from lib.datasets import JsonlCaptionDataset
from lib.embeddings import collect_bg_tokens, extract_bg_token


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Stable Diffusion with LoRA and textual inversion.")
    parser.add_argument("--pretrained_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--dataset_dir", type=str, default="data/Original")
    parser.add_argument("--output_dir", type=str, default="checkpoint/lora")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--random_flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--text_encoder_lr_ratio", type=float, default=0.5)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--balance_bg_tokens", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_rank", type=int, default=128)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--train_unet", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train_text_encoder", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--textual_inversion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bg_token_prefix", type=str, default="bg")
    parser.add_argument("--num_bg_tokens", type=int, default=None)
    parser.add_argument("--initializer_token", type=str, default="photo")
    parser.add_argument("--token_learning_rate", type=float, default=1e-3)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb_project", type=str, default="diffusion-lora")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_name", type=str, default="lora-run")
    parser.add_argument("--sample_every_n_epochs", type=int, default=10)
    parser.add_argument("--sample_prompt", type=str, default="")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--num_sample_images", type=int, default=4)
    parser.add_argument("--embedding_similarity_every_steps", type=int, default=100)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def save_learned_embeddings(save_path, text_encoder, token_ids, tokens):
    embedding_weight = text_encoder.get_input_embeddings().weight.detach().cpu()
    torch.save(
        {
            "tokens": tokens,
            "token_ids": token_ids,
            "embeddings": embedding_weight[token_ids],
        },
        save_path,
    )


def compute_embedding_similarity(text_encoder, token_ids):
    if len(token_ids) < 2:
        return None, None
    emb = text_encoder.get_input_embeddings().weight[token_ids]
    emb = F.normalize(emb, dim=-1)
    sim = emb @ emb.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    values = sim[mask]
    return values.mean().item(), values.max().item()


def log_validation(pipeline, args, accelerator, step, unet, text_encoder, bg_tokens, bg_token_ids):
    checkpoint_dir = Path(args.output_dir) / f"checkpoint-{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_text_encoder = accelerator.unwrap_model(text_encoder)
    if args.train_unet:
        unwrapped_unet.save_pretrained(checkpoint_dir / "unet_lora")
    if args.train_text_encoder:
        unwrapped_text_encoder.save_pretrained(checkpoint_dir / "text_encoder_lora")
    if args.textual_inversion and bg_token_ids:
        save_learned_embeddings(checkpoint_dir / "learned_bg_embeddings.pt", unwrapped_text_encoder, bg_token_ids, bg_tokens)

    if args.wandb and accelerator.is_main_process:
        import wandb

        if wandb.run is not None:
            artifact = wandb.Artifact(name=f"lora-weights-step-{step}", type="model")
            artifact.add_dir(str(checkpoint_dir))
            wandb.log_artifact(artifact)

    if args.train_unet:
        pipeline.unet.eval()
    if args.train_text_encoder:
        pipeline.text_encoder.eval()

    prompt = args.sample_prompt or (f"a photo of {bg_tokens[0]}" if bg_tokens else "a photo")
    with torch.no_grad(), accelerator.autocast():
        images = pipeline(
            prompt=prompt,
            num_inference_steps=args.num_inference_steps,
            num_images_per_prompt=args.num_sample_images,
            generator=torch.Generator(device=accelerator.device).manual_seed(args.seed),
        ).images

    if args.wandb:
        import wandb

        accelerator.log(
            {"validation/images": [wandb.Image(img, caption=f"{prompt} (step: {step})") for img in images]},
            step=step,
        )

    if args.train_unet:
        pipeline.unet.train()
    if args.train_text_encoder:
        pipeline.text_encoder.train()
    torch.cuda.empty_cache()


def main():
    args = parse_args()
    setup_logging(args.verbose)
    train_unet = args.train_unet
    train_text_encoder = args.train_text_encoder
    train_new_token_only = args.textual_inversion
    if train_new_token_only and train_text_encoder:
        train_text_encoder = False
        args.train_text_encoder = False
    if not train_unet and not train_text_encoder and not train_new_token_only:
        raise ValueError("no trainable target selected")

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="wandb" if args.wandb else None,
    )
    if args.wandb and accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.wandb_project,
            config=vars(args),
            init_kwargs={"wandb": {"entity": args.wandb_entity, "name": args.wandb_name}},
        )

    accelerate_set_seed(args.seed)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model, subfolder="text_encoder", torch_dtype=weight_dtype
    )
    vae = AutoencoderKL.from_pretrained(args.pretrained_model, subfolder="vae", torch_dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model, subfolder="unet", torch_dtype=weight_dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler")
    vae.requires_grad_(False)
    vae.to(accelerator.device)

    labels_path = Path(args.dataset_dir) / "labels.jsonl"
    bg_tokens = collect_bg_tokens(labels_path, args.bg_token_prefix)
    if args.num_bg_tokens is not None:
        bg_tokens = [f"<{args.bg_token_prefix}_{i}>" for i in range(int(args.num_bg_tokens))]
    if not bg_tokens:
        raise ValueError("no bg tokens found in labels.jsonl")

    tokenizer.add_tokens(bg_tokens)
    text_encoder.resize_token_embeddings(len(tokenizer))
    bg_token_ids = tokenizer.convert_tokens_to_ids(bg_tokens)

    init_ids = tokenizer.encode(args.initializer_token, add_special_tokens=False)
    embedding_layer = text_encoder.get_input_embeddings()
    with torch.no_grad():
        init_vec = embedding_layer.weight[init_ids].mean(dim=0) if init_ids else embedding_layer.weight.mean(dim=0)
        for token_id in bg_token_ids:
            embedding_layer.weight[token_id] = init_vec.clone()

    lora_config_unet = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    lora_config_text = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    if train_unet:
        unet = get_peft_model(unet, lora_config_unet)
    else:
        unet.requires_grad_(False)
    if train_text_encoder:
        text_encoder = get_peft_model(text_encoder, lora_config_text)
    else:
        text_encoder.requires_grad_(False)
    if train_new_token_only:
        text_encoder.requires_grad_(False)
        embedding_layer = text_encoder.get_input_embeddings()
        embedding_layer.weight.requires_grad_(True)

        def _grad_mask(grad):
            idx_tensor = torch.tensor(bg_token_ids, dtype=torch.long, device=grad.device)
            masked = torch.zeros_like(grad)
            masked[idx_tensor] = grad[idx_tensor]
            return masked

        embedding_layer.weight.register_hook(_grad_mask)

    if train_unet:
        for param in unet.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)
    if train_text_encoder:
        for param in text_encoder.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)
    if train_new_token_only:
        text_encoder.get_input_embeddings().weight.data = text_encoder.get_input_embeddings().weight.data.to(torch.float32)

    param_groups = []
    if train_unet:
        param_groups.append({
            "params": [p for p in unet.parameters() if p.requires_grad],
            "lr": args.learning_rate,
            "weight_decay": args.weight_decay,
        })
    if train_text_encoder:
        param_groups.append({
            "params": [p for p in text_encoder.parameters() if p.requires_grad],
            "lr": args.learning_rate * args.text_encoder_lr_ratio,
            "weight_decay": args.weight_decay,
        })
    if train_new_token_only:
        param_groups.append({
            "params": [text_encoder.get_input_embeddings().weight],
            "lr": args.token_learning_rate,
            "weight_decay": 0.0,
        })
    optimizer = torch.optim.AdamW(param_groups)

    dataset = JsonlCaptionDataset(
        data_dir=args.dataset_dir,
        tokenizer=tokenizer,
        size=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
    )
    sampler = None
    if args.balance_bg_tokens:
        bg_list = [extract_bg_token(entry.get("text", "")) or "__none__" for entry in dataset.entries]
        counts = Counter(bg_list)
        sample_weights = [1.0 / counts[token] for token in bg_list]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    unet, text_encoder, optimizer, train_dataloader = accelerator.prepare(
        unet, text_encoder, optimizer, train_dataloader
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    lr_scheduler = get_scheduler(
        "constant_with_warmup",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=max_train_steps,
    )
    lr_scheduler = accelerator.prepare(lr_scheduler)

    if accelerator.is_main_process:
        pipeline = StableDiffusionPipeline.from_pretrained(
            args.pretrained_model,
            unet=accelerator.unwrap_model(unet),
            text_encoder=accelerator.unwrap_model(text_encoder),
            vae=vae,
            tokenizer=tokenizer,
            safety_checker=None,
        )
        pipeline.scheduler = noise_scheduler
        pipeline = pipeline.to(accelerator.device)
        pipeline.set_progress_bar_config(disable=True)

    global_step = 0
    progress_bar = tqdm(total=max_train_steps, disable=not accelerator.is_local_main_process)
    unet.train()
    text_encoder.train()

    for epoch in range(args.num_train_epochs):
        for batch in train_dataloader:
            with accelerator.accumulate(unet, text_encoder):
                pixel_values = batch["pixel_values"].to(dtype=weight_dtype)
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_params = [p for group in optimizer.param_groups for p in group["params"]]
                    accelerator.clip_grad_norm_(grad_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                if global_step % args.logging_steps == 0:
                    accelerator.log(
                        {"train/loss": loss.item(), "train/lr": lr_scheduler.get_last_lr()[0], "train/epoch": epoch},
                        step=global_step,
                    )
                if train_new_token_only and global_step % args.embedding_similarity_every_steps == 0:
                    sim_mean, sim_max = compute_embedding_similarity(
                        accelerator.unwrap_model(text_encoder), bg_token_ids
                    )
                    if sim_mean is not None:
                        accelerator.log(
                            {"train/bg_token_sim_mean": sim_mean, "train/bg_token_sim_max": sim_max},
                            step=global_step,
                        )
                progress_bar.set_postfix(loss=loss.detach().item(), lr=lr_scheduler.get_last_lr()[0], epoch=epoch)

        if accelerator.is_main_process and (epoch + 1) % args.sample_every_n_epochs == 0:
            log_validation(pipeline, args, accelerator, global_step, unet, text_encoder, bg_tokens, bg_token_ids)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        unwrapped_unet = accelerator.unwrap_model(unet)
        unwrapped_text_encoder = accelerator.unwrap_model(text_encoder)
        if train_unet:
            unwrapped_unet.save_pretrained(output_dir / "unet_lora")
        if train_text_encoder:
            unwrapped_text_encoder.save_pretrained(output_dir / "text_encoder_lora")
        if train_new_token_only and bg_token_ids:
            save_learned_embeddings(output_dir / "learned_bg_embeddings.pt", unwrapped_text_encoder, bg_token_ids, bg_tokens)
    accelerator.end_training()


if __name__ == "__main__":
    main()
