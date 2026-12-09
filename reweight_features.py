import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lib.utils import get_device, parse_name_list, resolve_path, set_seed, setup_logging
from lib.datasets import FolderDataset, GeneratedDFRDataset, build_class_to_idx, classification_transforms
from lib.models import build_resnet, load_state_dict, logistic_head_to_linear
from lib.embeddings import build_token_merge_map


def parse_args():
    parser = argparse.ArgumentParser(description="Deep feature reweighting on generated calibration images.")
    parser.add_argument("--data_root", type=str, default="data/Original")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument("--val_dir", type=str, default="data/generated/val")
    parser.add_argument("--class_names", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoint/downstream/base_model/best.pth")
    parser.add_argument("--learned_embeddings_path", type=str, default="checkpoint/lora/learned_bg_embeddings.pt")
    parser.add_argument("--model_type", type=str, default="resnet50")
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--samples_per_token", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--output_dir", type=str, default="checkpoint/dfr")
    parser.add_argument("--diversity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--similarity_multiplier", type=float, default=6.0)
    parser.add_argument("--penalty", type=str, default="l1")
    parser.add_argument("--solver", type=str, default="liblinear")
    parser.add_argument("--c_options", type=float, nargs="+", default=[1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01])
    parser.add_argument("--class_weight_options", type=float, nargs="+", default=[1.0, 2.0, 3.0, 10.0, 100.0, 300.0, 1000.0])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def extract_embeddings(model, dataloader, device):
    model.eval()
    all_embeddings, all_labels, all_groups = [], [], []
    with torch.no_grad():
        for images, labels, groups in tqdm(dataloader, desc="extract"):
            features = model(images.to(device))
            all_embeddings.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            all_groups.append(groups.numpy())
    return np.concatenate(all_embeddings), np.concatenate(all_labels), np.concatenate(all_groups)


def worst_group_acc(preds, y, g):
    accs = []
    for y_cls in np.unique(y):
        for g_cls in np.unique(g):
            if int(g_cls) < 0:
                continue
            mask = (y == y_cls) & (g == g_cls)
            if np.sum(mask) > 0:
                accs.append(np.mean(preds[mask] == y[mask]))
    if not accs:
        return float(np.mean(preds == y))
    return float(np.min(accs))


def main():
    args = parse_args()
    setup_logging(args.verbose)
    set_seed(args.seed)
    device = get_device(args.device)
    project_root = Path(__file__).resolve().parent

    data_root = resolve_path(args.data_root, [project_root, Path.cwd()])
    test_dir = data_root / args.test_split
    val_dir = resolve_path(args.val_dir, [project_root, Path.cwd()])
    checkpoint_path = str(resolve_path(args.checkpoint_path, [project_root, Path.cwd()]))
    embeddings_path = str(resolve_path(args.learned_embeddings_path, [project_root, Path.cwd()]))

    class_names = parse_name_list(args.class_names)
    class_to_idx = build_class_to_idx(class_names or None, val_dir, test_dir)
    num_classes = args.num_classes if args.num_classes is not None else len(class_to_idx)

    train_transform = classification_transforms(args.resolution, train=True)
    eval_transform = classification_transforms(args.resolution, train=False)

    token_to_group = {}
    if args.diversity:
        if not Path(embeddings_path).exists():
            raise FileNotFoundError(f"learned embeddings not found: {embeddings_path}")
        token_to_group, _, _, _ = build_token_merge_map(embeddings_path, args.similarity_multiplier)

    train_set = GeneratedDFRDataset(
        val_dir,
        class_to_idx,
        transform=train_transform,
        token_to_group=token_to_group,
        samples_per_token=args.samples_per_token,
        mode="train",
        seed=args.seed,
    )
    val_set = GeneratedDFRDataset(
        val_dir,
        class_to_idx,
        transform=eval_transform,
        token_to_group=token_to_group,
        samples_per_token=args.samples_per_token,
        mode="val",
        seed=args.seed,
    )
    test_set = FolderDataset(test_dir, class_to_idx, transform=eval_transform) if test_dir.exists() else None

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = (
        DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if test_set is not None
        else None
    )

    model, in_features = build_resnet(args.model_type, num_classes, pretrained=False, device="cpu")
    if Path(checkpoint_path).exists():
        load_state_dict(model, checkpoint_path)
    model.fc = nn.Identity()
    model = model.to(device)

    x_train, y_train, g_train = extract_embeddings(model, train_loader, device)
    x_val, y_val, g_val = extract_embeddings(model, val_loader, device)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = y_test = g_test = None
    if test_loader is not None:
        x_test, y_test, g_test = extract_embeddings(model, test_loader, device)
        x_test = scaler.transform(x_test)

    cw_opts = [{0: 1.0, 1: 1.0}]
    for weight in args.class_weight_options:
        cw_opts.append({0: 1.0, 1: weight})
        cw_opts.append({0: weight, 1: 1.0})

    best_val_wg = -1.0
    best_model = None
    best_hypers = {}
    for c in tqdm(args.c_options, desc="grid C"):
        for cw in cw_opts:
            logreg = LogisticRegression(
                penalty=args.penalty,
                C=c,
                solver=args.solver,
                class_weight=cw,
                random_state=args.seed,
                max_iter=1000,
            )
            logreg.fit(x_train, y_train)
            preds_val = logreg.predict(x_val)
            val_wg = worst_group_acc(preds_val, y_val, g_val)
            if val_wg > best_val_wg:
                best_val_wg = val_wg
                best_model = logreg
                best_hypers = {"C": c, "class_weight": cw}

    test_acc = test_wg = 0.0
    if x_test is not None:
        preds_test = best_model.predict(x_test)
        test_acc = float(np.mean(preds_test == y_test))
        test_wg = worst_group_acc(preds_test, y_test, g_test)

    model.fc = logistic_head_to_linear(
        best_model.coef_, best_model.intercept_, scaler, num_classes, in_features
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "dfr_best_model.pth"
    torch.save(model.state_dict(), save_path)

    result = {
        "samples_per_token": args.samples_per_token,
        "seed": args.seed,
        "best_val_wg_acc": float(best_val_wg),
        "test_acc": float(test_acc),
        "test_wg_acc": float(test_wg),
        "best_C": float(best_hypers.get("C", 0.0)),
        "best_class_weight": best_hypers.get("class_weight"),
        "model_path": str(save_path),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    del model, best_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
