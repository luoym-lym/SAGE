import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm

from lib.utils import get_device, parse_name_list, resolve_path, set_seed, setup_logging
from lib.datasets import FolderDataset, GeneratedImageDataset, build_class_to_idx, classification_transforms
from lib.evaluation import evaluate
from lib.models import build_resnet
from lib.embeddings import build_token_merge_map


def parse_args():
    parser = argparse.ArgumentParser(description="Train a downstream classifier on original and generated images.")
    parser.add_argument("--data_root", type=str, default="data/Original")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument("--generated_train_dir", type=str, default="data/generated/train")
    parser.add_argument("--generated_val_dir", type=str, default="data/generated/val")
    parser.add_argument("--class_names", type=str, default="")
    parser.add_argument("--model_type", type=str, default="resnet50")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train_base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train_mixed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--diversity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--similarity_multiplier", type=float, default=2.5)
    parser.add_argument("--learned_embeddings_path", type=str, default="checkpoint/lora/learned_bg_embeddings.pt")
    parser.add_argument("--output_dir_base", type=str, default="checkpoint/downstream/base_model")
    parser.add_argument("--output_dir_mixed", type=str, default="checkpoint/downstream/mixed_model")
    parser.add_argument("--save_every_epoch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb_project", type=str, default="downstream")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_name", type=str, default="downstream")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def train_loop(active_tasks, val_loader, test_loader, args, device):
    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            config=vars(args),
            reinit=True,
        )

    criterion = nn.CrossEntropyLoss()
    for mode, task in active_tasks.items():
        task["optimizer"] = optim.SGD(
            task["model"].parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        task["scheduler"] = optim.lr_scheduler.CosineAnnealingLR(task["optimizer"], T_max=args.num_epochs)
        Path(task["output_dir"]).mkdir(parents=True, exist_ok=True)
        task["best_val_wg_acc"] = -1.0
        task["best_model_path"] = Path(task["output_dir"]) / "best.pth"

    for epoch in range(args.num_epochs):
        log_dict = {}
        for mode, task in active_tasks.items():
            model = task["model"]
            optimizer = task["optimizer"]
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            progress = tqdm(task["loader"], desc=f"epoch {epoch + 1}/{args.num_epochs} [{mode}]")
            for inputs, labels, _ in progress:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                progress.set_postfix(loss=loss.item())
            task["scheduler"].step()
            log_dict[f"{mode}/train_loss"] = running_loss / max(total, 1)
            log_dict[f"{mode}/train_acc"] = correct / max(total, 1)

        for mode, task in active_tasks.items():
            model = task["model"]
            _, val_acc, val_wg_acc, _ = evaluate(model, val_loader, criterion, device)
            _, test_acc, test_wg_acc, _ = evaluate(model, test_loader, criterion, device)
            log_dict[f"{mode}/val_acc"] = val_acc
            log_dict[f"{mode}/val_wg_acc"] = val_wg_acc
            log_dict[f"{mode}/test_acc"] = test_acc
            log_dict[f"{mode}/test_wg_acc"] = test_wg_acc

            out_dir = Path(task["output_dir"])
            last_path = out_dir / "last.pth"
            torch.save(model.state_dict(), last_path)
            if args.save_every_epoch:
                torch.save(model.state_dict(), out_dir / f"epoch_{epoch + 1}.pth")
            if val_wg_acc > task["best_val_wg_acc"]:
                task["best_val_wg_acc"] = val_wg_acc
                task["best_model_path"] = out_dir / "best.pth"
                torch.save(model.state_dict(), task["best_model_path"])

        if run is not None:
            run.log(log_dict)

    if run is not None:
        import wandb

        for mode, task in active_tasks.items():
            artifact = wandb.Artifact(f"{mode}-best-model", type="model")
            artifact.add_file(str(task["best_model_path"]))
            run.log_artifact(artifact)
        run.finish()


def main():
    args = parse_args()
    setup_logging(args.verbose)
    set_seed(args.seed)
    device = get_device(args.device)
    project_root = Path(__file__).resolve().parent

    data_root = resolve_path(args.data_root, [project_root, Path.cwd()])
    train_dir = data_root / args.train_split
    test_dir = data_root / args.test_split
    gen_train_dir = resolve_path(args.generated_train_dir, [project_root, Path.cwd()])
    gen_val_dir = resolve_path(args.generated_val_dir, [project_root, Path.cwd()])

    class_names = parse_name_list(args.class_names)
    class_to_idx = build_class_to_idx(class_names or None, train_dir, test_dir, gen_train_dir, gen_val_dir)
    num_classes = args.num_classes if args.num_classes is not None else len(class_to_idx)

    train_transform = classification_transforms(args.resolution, train=True)
    eval_transform = classification_transforms(args.resolution, train=False)

    orig_train = FolderDataset(train_dir, class_to_idx, transform=train_transform)
    test_dataset = FolderDataset(test_dir, class_to_idx, transform=eval_transform)

    token_to_group = {}
    embeddings_path = str(resolve_path(args.learned_embeddings_path, [project_root, Path.cwd()]))
    if args.diversity:
        if not Path(embeddings_path).exists():
            raise FileNotFoundError(f"learned embeddings not found: {embeddings_path}")
        token_to_group, _, _, _ = build_token_merge_map(embeddings_path, args.similarity_multiplier)

    val_dataset = GeneratedImageDataset(
        gen_val_dir, class_to_idx, transform=eval_transform, token_to_group=token_to_group
    )
    gen_dataset = GeneratedImageDataset(gen_train_dir, class_to_idx, transform=train_transform)
    mixed_train = ConcatDataset([orig_train, gen_dataset])

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    active_tasks = {}
    if args.train_base:
        active_tasks["base"] = {
            "model": build_resnet(args.model_type, num_classes, args.pretrained, device)[0],
            "loader": DataLoader(orig_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
            "output_dir": args.output_dir_base,
        }
    if args.train_mixed:
        active_tasks["mixed"] = {
            "model": build_resnet(args.model_type, num_classes, args.pretrained, device)[0],
            "loader": DataLoader(mixed_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
            "output_dir": args.output_dir_mixed,
        }
    if not active_tasks:
        raise ValueError("no training modes selected")

    train_loop(active_tasks, val_loader, test_loader, args, device)


if __name__ == "__main__":
    main()
