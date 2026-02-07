"""
Training and inference for Part 1 reactivity; optional export for Part 2.
"""
import os
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import RNAReactivityModel
from dataset import (
    RNAReactivityDataset,
    RNATestDataset,
    collate_train,
    collate_test,
)


def load_config(path="config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_reactivity_columns(df, max_pos=600):
    """Find reactivity and error columns (reactivity_0001, reactivity_0002, ...)."""
    reac = [c for c in df.columns if c.startswith("reactivity_") and not c.startswith("reactivity_error")]
    reac = sorted(reac, key=lambda x: int(x.split("_")[1]))
    err = [c for c in df.columns if c.startswith("reactivity_error_")]
    err = sorted(err, key=lambda x: int(x.split("_")[2]))
    return reac[:max_pos], err[:max_pos] if err else None


def prepare_train_from_csv(train_path, max_seq_len=512):
    """Load train_data.csv (Ribonanza/Part1 style) into sequences and labels."""
    df = pd.read_csv(train_path, nrows=None)
    reac_cols, _ = get_reactivity_columns(df, max_pos=max_seq_len)
    if not reac_cols:
        raise ValueError("No reactivity_xxxx columns in train CSV")
    n_pos = len(reac_cols)

    if "experiment_type" in df.columns and "sequence_id" in df.columns:
        # Ribonanza long format: two rows per sequence_id (DMS_MaP, 2A3_MaP)
        seq_df = df[["sequence_id", "sequence"]].drop_duplicates("sequence_id")
        seq_id_to_seq = dict(zip(seq_df["sequence_id"], seq_df["sequence"]))
        sequences = []
        labels = []
        for sid, grp in df.groupby("sequence_id"):
            sequences.append(seq_id_to_seq[sid])
            rows = grp[reac_cols].values
            if len(rows) >= 2:
                # (2, L) with DMS and 2A3; order may vary
                exps = grp["experiment_type"].tolist()
                dms_row = 0 if "DMS" in str(exps[0]).upper() else 1
                lab = np.stack([rows[1 - dms_row], rows[dms_row]], axis=1)
            else:
                lab = np.tile(rows[0][:, None], (1, 2))
            labels.append(lab)
        labels = np.array(labels, dtype=object)
    elif "sequence" in df.columns:
        # one row per sequence; reactivity columns are interleaved or separate
        sequences = df["sequence"].astype(str).tolist()
        if len(reac_cols) == n_pos and all("reactivity_" in c for c in reac_cols):
            lab_flat = df[reac_cols].values
            labels = lab_flat.reshape(len(df), n_pos, 2) if lab_flat.shape[1] == n_pos * 2 else lab_flat.reshape(len(df), -1, 2)
        else:
            labels = df[reac_cols].values.reshape(len(df), n_pos, 2)
    else:
        raise ValueError("Unsupported train_data format: need sequence_id+sequence+experiment_type or sequence+reactivity_*")

    if not isinstance(labels, np.ndarray) or labels.dtype == object:
        out_labs = [np.nan_to_num(lab, nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1).astype(np.float32) for lab in labels]
    else:
        labels = np.nan_to_num(labels, nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1)
        out_labs = list(labels)
    out_seqs = []
    out_labs_final = []
    for s, lab in zip(sequences, out_labs):
        lab = np.asarray(lab)
        L = min(len(s), lab.shape[0], max_seq_len)
        out_seqs.append(s[:L])
        out_labs_final.append(lab[:L])
    return out_seqs, out_labs_final


def prepare_test_from_csv(test_path, id_col="sequence_id", seq_col="sequence"):
    df = pd.read_csv(test_path)
    if id_col in df.columns:
        ids = df[id_col].tolist()
    else:
        ids = list(range(len(df)))
    sequences = df[seq_col].astype(str).tolist()
    return sequences, ids


def run_train(cfg, train_sequences, train_labels, device, save_path="model.pt"):
    dataset = RNAReactivityDataset(train_sequences, train_labels, flip_aug=cfg.get("use_flip_aug", True))
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collate_train,
        num_workers=0,
        pin_memory=False,
    )
    model = RNAReactivityModel(
        ninp=cfg["ninp"],
        nhead=cfg["nhead"],
        nlayers=cfg["nlayers"],
        dim_feedforward=cfg["ninp"] * 4,
        dropout=cfg["dropout"],
        max_len=cfg.get("max_seq_len", 512),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 1e-4))
    crit = nn.L1Loss(reduction="none")
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        n = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}"):
            seq = batch["sequence"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            pred = model(seq, mask=mask)
            loss = (crit(pred, labels) * mask.unsqueeze(-1)).sum() / (mask.sum() * 2 + 1e-8)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n += 1
        print(f"Epoch {epoch+1} train_loss={total_loss/n:.4f}")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    return model


def run_inference(model, test_sequences, test_ids, cfg, device, batch_size=None):
    batch_size = batch_size or cfg.get("test_batch_size", 16)
    dataset = RNATestDataset(test_sequences, test_ids)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_test, num_workers=0)
    model.eval()
    all_preds = []
    all_ids = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            seq = batch["sequence"].to(device)
            mask = batch["mask"].to(device)
            length = batch["length"]
            pred = model(seq, mask=mask)
            for i in range(pred.size(0)):
                L = length[i].item()
                all_preds.append(pred[i, :L].cpu().numpy())
                all_ids.append(batch["id"][i])
    return all_preds, all_ids


def build_submission_parquet(preds_by_id, test_df, sample_sub_path, out_path, id_min_col="id_min", id_max_col="id_max", id_col="sequence_id"):
    """Build submission: one row per position id, columns id, reactivity_DMS_MaP, reactivity_2A3_MaP."""
    id_col = id_col if id_col in test_df.columns else (test_df.columns[0] if "sequence_id" not in test_df.columns else "sequence_id")
    if id_min_col not in test_df.columns:
        test_df = test_df.copy()
        test_df[id_min_col] = 0
        test_df[id_max_col] = test_df["sequence"].str.len() - 1
        if id_col not in test_df.columns:
            test_df[id_col] = list(range(len(test_df)))
    rows = []
    for _, row in test_df.iterrows():
        sid = row[id_col]
        id_min, id_max = int(row[id_min_col]), int(row[id_max_col])
        pred = preds_by_id.get(sid)
        if pred is None:
            pred = np.zeros((id_max - id_min + 1, 2))
        for pos, global_id in enumerate(range(id_min, id_max + 1)):
            r = pred[pos] if pos < len(pred) else [0.0, 0.0]
            rows.append({"id": global_id, "reactivity_DMS_MaP": float(r[0]), "reactivity_2A3_MaP": float(r[1])})
    sub = pd.DataFrame(rows)
    if sample_sub_path and os.path.isfile(sample_sub_path):
        sample = pd.read_csv(sample_sub_path)
        if len(sample) == len(sub) and "id" in sample.columns:
            sub = sample[["id"]].copy()
            sub["reactivity_DMS_MaP"] = [r["reactivity_DMS_MaP"] for r in rows]
            sub["reactivity_2A3_MaP"] = [r["reactivity_2A3_MaP"] for r in rows]
    sub = sub.round(decimals=4)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sub.to_parquet(out_path, index=False)
    return sub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--train_data", default=None, help="train_data.csv or train_data.parquet")
    parser.add_argument("--test_data", default=None, help="test_sequences.csv")
    parser.add_argument("--sample_submission", default=None)
    parser.add_argument("--output", default="outputs/submission.parquet")
    parser.add_argument("--model_save", default="outputs/model.pt")
    parser.add_argument("--skip_train", action="store_true", help="Only run inference with saved model")
    parser.add_argument("--export_for_part2", default=None, help="Save reactivity .npz for Part 2 pipeline")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.skip_train and args.train_data:
        train_seqs, train_labels = prepare_train_from_csv(args.train_data, cfg.get("max_seq_len", 512))
        model = run_train(cfg, train_seqs, train_labels, device, save_path=args.model_save)
    else:
        model = RNAReactivityModel(
            ninp=cfg["ninp"],
            nhead=cfg["nhead"],
            nlayers=cfg["nlayers"],
            dim_feedforward=cfg["ninp"] * 4,
            dropout=cfg["dropout"],
            max_len=cfg.get("max_seq_len", 512),
        ).to(device)
        model.load_state_dict(torch.load(args.model_save, map_location=device))

    if args.test_data:
        test_seqs, test_ids = prepare_test_from_csv(args.test_data)
        preds, ids = run_inference(model, test_seqs, test_ids, cfg, device)
        preds_by_id = dict(zip(ids, preds))
        test_df = pd.read_csv(args.test_data)
        if "id_min" not in test_df.columns and "id_max" not in test_df.columns:
            test_df["id_min"] = 0
            test_df["id_max"] = test_df["sequence"].str.len() - 1
            if "sequence_id" in test_df.columns:
                pass
            else:
                test_df["sequence_id"] = test_df.index
        build_submission_parquet(preds_by_id, test_df, args.sample_submission, args.output, id_col="sequence_id")
        if args.export_for_part2:
            np.savez(args.export_for_part2, **{str(k): v for k, v in preds_by_id.items()})
            print(f"Saved reactivity for Part 2: {args.export_for_part2}")


if __name__ == "__main__":
    main()
