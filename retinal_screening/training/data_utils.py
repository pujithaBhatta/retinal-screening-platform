"""training/data_utils.py -- one place that builds loaders, so every model sees the identical split."""
import torch
from torch.utils.data import DataLoader

from data.odir_dataset import ODIRDatasetIndex, patient_level_split, compute_pos_weight
from data.dataset import ODIRTorchDataset
from preprocessing.transforms import get_train_transforms, get_eval_transforms
from utils.config import CFG


def build_dataloaders():
    index = ODIRDatasetIndex()
    index.print_summary()
    tr, va, te = patient_level_split(index)
    print(f"Split sizes -> train {len(tr)} | val {len(va)} | test {len(te)}")
    pin = torch.cuda.is_available()
    kw = dict(batch_size=CFG.BATCH_SIZE, num_workers=0, pin_memory=pin)
    return {
        "train_loader": DataLoader(ODIRTorchDataset(tr, get_train_transforms()), shuffle=True, drop_last=True, **kw),
        "val_loader": DataLoader(ODIRTorchDataset(va, get_eval_transforms()), shuffle=False, **kw),
        "test_loader": DataLoader(ODIRTorchDataset(te, get_eval_transforms()), shuffle=False, **kw),
        "pos_weight": compute_pos_weight(tr), "index": index,
        "train_samples": tr, "val_samples": va, "test_samples": te}
