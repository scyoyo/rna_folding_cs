"""
Dataset and collate for RNA reactivity (Part 1). Uses pandas; no polars.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


TOKEN_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}


def seq_to_ids(seq):
    return [TOKEN_MAP.get(s, 4) for s in seq]  # 4 = padding


class RNAReactivityDataset(Dataset):
    """Train: sequences + labels (reactivity)."""

    def __init__(self, sequences, labels, flip_aug=False):
        # sequences: list of str
        # labels: (N, L, 2) or list of (L, 2) for variable length
        self.sequences = sequences
        self.labels = labels
        self.flip_aug = flip_aug

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        seq = self.sequences[i]
        lab = self.labels[i]  # (L, 2)
        seq_ids = np.array(seq_to_ids(seq), dtype=np.int64)
        if self.flip_aug and np.random.rand() > 0.5:
            seq_ids = np.flip(seq_ids).copy()
            lab = np.flip(lab, axis=0).copy()
        return {
            "sequence": torch.from_numpy(seq_ids),
            "labels": torch.from_numpy(lab.astype(np.float32)),
            "length": len(seq_ids),
        }


class RNATestDataset(Dataset):
    """Test: sequences only."""

    def __init__(self, sequences, ids=None):
        self.sequences = sequences
        self.ids = ids if ids is not None else list(range(len(sequences)))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        seq = self.sequences[i]
        seq_ids = np.array(seq_to_ids(seq), dtype=np.int64)
        return {
            "sequence": torch.from_numpy(seq_ids),
            "length": len(seq_ids),
            "id": self.ids[i],
        }


def collate_train(batch):
    max_len = max(b["length"] for b in batch)
    seqs = []
    labels = []
    masks = []
    for b in batch:
        L = b["length"]
        seq = torch.nn.functional.pad(b["sequence"], (0, max_len - L), value=4)
        lab = torch.nn.functional.pad(b["labels"], (0, 0, 0, max_len - L), value=0.0)
        mask = torch.zeros(max_len, dtype=torch.bool)
        mask[:L] = True
        seqs.append(seq)
        labels.append(lab)
        masks.append(mask)
    return {
        "sequence": torch.stack(seqs),
        "labels": torch.stack(labels),
        "mask": torch.stack(masks),
        "length": torch.tensor([b["length"] for b in batch]),
    }


def collate_test(batch):
    max_len = max(b["length"] for b in batch)
    seqs = []
    masks = []
    lengths = []
    ids = []
    for b in batch:
        L = b["length"]
        seq = torch.nn.functional.pad(b["sequence"], (0, max_len - L), value=4)
        mask = torch.zeros(max_len, dtype=torch.bool)
        mask[:L] = True
        seqs.append(seq)
        masks.append(mask)
        lengths.append(L)
        ids.append(b["id"])
    return {
        "sequence": torch.stack(seqs),
        "mask": torch.stack(masks),
        "length": torch.tensor(lengths),
        "id": ids,
    }
