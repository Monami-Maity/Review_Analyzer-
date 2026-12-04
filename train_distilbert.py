"""Fine-tune DistilBERT with a plain PyTorch loop. Use a GPU (Google Colab).

    python train_distilbert.py --task sentiment
    python train_distilbert.py --task topic --epochs 4

After every epoch the model is scored on the validation set. The best model so
far is saved, including across runs with different settings, as long as the
training and validation data have not changed.
"""
import argparse
import json
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from utils import data_fingerprint, labels_for, load_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(frame, tokenizer, label_to_id, max_length, batch_size, shuffle):
    items = list(zip(frame["text"], (label_to_id[x] for x in frame["label"])))

    def collate(batch):
        texts, targets = zip(*batch)
        # Pad only to the longest review in this batch, which saves time.
        encoded = tokenizer(list(texts), truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
        return encoded, torch.tensor(targets, dtype=torch.long)

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_ids(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for encoded, batch_targets in loader:
        logits = model(**encoded.to(device)).logits
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(batch_targets.tolist())
    return predictions, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["sentiment", "topic"])
    parser.add_argument("--epochs", type=int, help="Default: 3 for sentiment, 5 for topic")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, help="Default: 32 for sentiment, 16 for topic")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--class-weight", choices=["none", "sqrt", "balanced"], default="sqrt")
    parser.add_argument("--model-name", default=config.DISTILBERT_NAME)
    args = parser.parse_args()

    epochs = args.epochs or (3 if args.task == "sentiment" else 5)
    batch_size = args.batch_size or (32 if args.task == "sentiment" else 16)
    max_length = args.max_length or config.MAX_LENGTH[args.task]

    set_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: no GPU. In Colab choose Runtime > Change runtime type > GPU.")

    train = load_split(args.task, "train")
    val = load_split(args.task, "val")
    labels = labels_for(args.task, pd.concat([train, val]))
    label_to_id = {name: i for i, name in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id=label_to_id).to(device)

    train_loader = make_loader(train, tokenizer, label_to_id, max_length, batch_size, shuffle=True)
    val_loader = make_loader(val, tokenizer, label_to_id, max_length, 64, shuffle=False)

    weights = None
    if args.class_weight != "none":
        values = compute_class_weight("balanced", classes=np.array(labels), y=train["label"].to_numpy())
        if args.class_weight == "sqrt":
            values = np.sqrt(values)
        weights = torch.tensor(values, dtype=torch.float32, device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir = config.MODELS_DIR / f"distilbert_{args.task}"
    meta_path = output_dir / "meta.json"
    fingerprint = data_fingerprint(train, val)
    best_score = -1.0
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if previous.get("data_fingerprint") == fingerprint:
            best_score = previous["val_macro_f1"]
            print(f"Best saved model so far: validation macro F1 {best_score:.4f}")

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started, total_loss = time.time(), 0.0
        for step, (encoded, targets) in enumerate(train_loader, start=1):
            encoded, targets = encoded.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(**encoded).logits
                loss = loss_function(logits.float(), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:  # skip if the optimizer step was skipped
                scheduler.step()
            total_loss += loss.item()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {total_loss / step:.4f}", flush=True)

        predictions, targets_list = predict_ids(model, val_loader, device)
        score = f1_score(targets_list, predictions, labels=list(range(len(labels))),
                         average="macro", zero_division=0)
        minutes = (time.time() - started) / 60
        print(f"Epoch {epoch}: train loss {total_loss / len(train_loader):.4f}, "
              f"validation macro F1 {score:.4f} ({minutes:.1f} min)")
        history.append({
            "run": datetime.now().isoformat(timespec="seconds"), "epoch": epoch, "lr": args.lr,
            "batch_size": batch_size, "max_length": max_length, "class_weight": args.class_weight,
            "train_loss": total_loss / len(train_loader), "val_macro_f1": score,
            "data_fingerprint": fingerprint,
        })

        if score > best_score:
            best_score = score
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            meta_path.write_text(json.dumps({
                "labels": labels, "max_length": max_length, "val_macro_f1": score,
                "data_fingerprint": fingerprint, "lr": args.lr, "batch_size": batch_size,
                "class_weight": args.class_weight, "epoch": epoch, "base_model": args.model_name,
            }, indent=2))
            print(f"  saved to {output_dir}")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log = config.OUTPUTS_DIR / f"distilbert_runs_{args.task}.csv"
    pd.DataFrame(history).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"Done. Best validation macro F1: {best_score:.4f}. Run log: {log}")


if __name__ == "__main__":
    main()
