import argparse
import json
from collections import defaultdict
from pathlib import Path

import clip
import numpy as np
import torch
from sklearn.cluster import AffinityPropagation
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lib.utils import get_device, parse_name_list, set_seed, setup_logging
from lib.datasets import ImagePathDataset, infer_class_names, list_images


def parse_args():
    parser = argparse.ArgumentParser(description="CLIP + Affinity Propagation background clustering.")
    parser.add_argument("--data_dir", type=str, default="data/Original")
    parser.add_argument("--splits", type=str, default="train,val")
    parser.add_argument("--class_names", type=str, default="")
    parser.add_argument("--output_jsonl", type=str, default="")
    parser.add_argument("--cluster_stats_file", type=str, default="checkpoint/cluster/cluster_stats.json")
    parser.add_argument("--clip_model", type=str, default="ViT-B/32")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ap_damping", type=float, default=0.5)
    parser.add_argument("--ap_preference_multiplier", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def extract_features(model, dataloader, device):
    model.eval()
    features = []
    paths = []
    with torch.no_grad():
        for images, batch_paths in tqdm(dataloader, desc="CLIP features"):
            images = images.to(device)
            feats = model.encode_image(images)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            features.append(feats.cpu().numpy())
            paths.extend(batch_paths)
    return np.concatenate(features), paths


def cluster_features(features, damping, preference_multiplier, seed):
    distances = euclidean_distances(features, squared=True)
    similarities = -distances
    mask = np.ones(similarities.shape, dtype=bool)
    np.fill_diagonal(mask, False)
    mean_similarity = float(np.mean(similarities[mask]))
    preference = mean_similarity * preference_multiplier
    ap = AffinityPropagation(damping=damping, preference=preference, random_state=seed)
    labels = ap.fit_predict(features)
    return labels, mean_similarity


def main():
    args = parse_args()
    setup_logging(args.verbose)
    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    splits = parse_name_list(args.splits)
    class_names = parse_name_list(args.class_names)
    if not class_names:
        class_names = infer_class_names(*(data_dir / split for split in splits))
    if not class_names:
        raise FileNotFoundError(f"no class folders under {data_dir} splits={splits}")

    output_jsonl = Path(args.output_jsonl) if args.output_jsonl else data_dir / "labels.jsonl"
    stats_path = Path(args.cluster_stats_file)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    model, preprocess = clip.load(args.clip_model, device=str(device) if device.type == "cuda" else "cpu")
    entries = []
    stats = defaultdict(int)
    cluster_offset = 0

    for class_name in class_names:
        paths = []
        for split in splits:
            class_dir = data_dir / split / class_name
            paths.extend(list_images(class_dir))
        if not paths:
            continue

        dataset = ImagePathDataset(paths, preprocess)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        features, valid_paths = extract_features(model, loader, device)
        labels, _ = cluster_features(
            features,
            args.ap_damping,
            args.ap_preference_multiplier,
            args.seed,
        )
        n_clusters = len(set(labels.tolist()))
        for path, cluster_id in zip(valid_paths, labels):
            global_id = int(cluster_id) + cluster_offset
            rel = Path(path).resolve().relative_to(data_dir.resolve()).as_posix()
            text = f"{class_name} <bg_{global_id}>"
            entries.append({"file_name": rel, "text": text})
            stats[text] += 1
        cluster_offset += n_clusters

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(dict(sorted(stats.items())), handle, indent=2)


if __name__ == "__main__":
    main()
