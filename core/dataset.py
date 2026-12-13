import re
from pathlib import Path

import numpy as np
import torch

from .config import FEATURE_DIM


def person_label(video_path: str | Path) -> str:
    """001-1.mp4 -> P001; если формат другой — имя файла."""
    stem = Path(video_path).stem
    m = re.match(r"^(\d{3})[-_]", stem)
    if m:
        return f"P{m.group(1)}"
    return stem


def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = [s.shape[0] for s in sequences]
    max_len = max(lengths)
    padded = []
    for s in sequences:
        if s.shape[0] < max_len:
            pad = np.zeros((max_len - s.shape[0], FEATURE_DIM), dtype=np.float32)
            s = np.concatenate([s, pad], axis=0)
        padded.append(s)
    x = torch.from_numpy(np.stack(padded, axis=0).astype(np.float32))
    y = torch.tensor(labels, dtype=torch.int64)
    return x, y, torch.tensor(lengths, dtype=torch.int64)


class GaitDataset(torch.utils.data.Dataset):
    def __init__(self, npz_path, label_map=None):
        data = np.load(str(npz_path), allow_pickle=True)
        self.sequences = list(data["sequences"])
        raw = [str(x) for x in data["labels"]]
        if label_map is None:
            label_map = {lab: i for i, lab in enumerate(sorted(set(raw)))}
        self.label_map = label_map
        self.labels = [label_map[x] for x in raw if x in label_map]
        if len(self.labels) != len(self.sequences):
            keep = [i for i, x in enumerate(raw) if x in label_map]
            self.sequences = [self.sequences[i] for i in keep]
            self.labels = [label_map[raw[i]] for i in keep]
        self.raw_labels = raw

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx].astype(np.float32), self.labels[idx]
