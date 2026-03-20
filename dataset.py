"""Classes Dataset PyTorch et augmentation SpecAugment."""

import torch
from torch.utils.data import Dataset
import torchaudio
from pathlib import Path


CLASS_TO_IDX = {"gac": 0, "org": 1, "pia": 2, "voi": 3}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


class SpecAugment:
    """Augmentation de donnees par masquage frequentiel et temporel."""

    def __init__(self, freq_mask_param=8, time_mask_param=20, num_masks=2):
        self.freq_masks = [
            torchaudio.transforms.FrequencyMasking(freq_mask_param)
            for _ in range(num_masks)
        ]
        self.time_masks = [
            torchaudio.transforms.TimeMasking(time_mask_param)
            for _ in range(num_masks)
        ]

    def __call__(self, spec):
        for fm in self.freq_masks:
            spec = fm(spec)
        for tm in self.time_masks:
            spec = tm(spec)
        return spec


class InstrumentTrainDataset(Dataset):
    """Dataset pour l'entrainement/validation (spectrogrammes pre-calcules)."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []  # (chemin .pt, index classe)

        for cls_name, cls_idx in CLASS_TO_IDX.items():
            cls_dir = self.root_dir / cls_name
            if not cls_dir.exists():
                continue
            for pt_file in sorted(cls_dir.glob("*.pt")):
                self.samples.append((pt_file, cls_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pt_path, label = self.samples[idx]
        spec = torch.load(pt_path, weights_only=True)

        if self.transform is not None:
            spec = self.transform(spec)

        return spec, label


class InstrumentTestDataset(Dataset):
    """Dataset pour le test (spectrogrammes pre-calcules + labels)."""

    def __init__(self, test_dir, labels_path):
        self.test_dir = Path(test_dir)
        self.labels = torch.load(labels_path, weights_only=False)
        self.files = sorted(self.test_dir.glob("*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        pt_path = self.files[idx]
        spec = torch.load(pt_path, weights_only=True)
        stem = pt_path.stem
        target_labels = self.labels.get(stem, [])
        return spec, target_labels, stem
