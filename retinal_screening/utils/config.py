"""utils/config.py -- loads config.yaml once and exposes the CFG singleton used everywhere."""
import os
import random
import yaml
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "config.yaml")


class Config:
    def __init__(self, raw: dict):
        ds = raw["dataset"]
        self.DATASET_ROOT = ds["DATASET_ROOT"]
        self.ANNOTATION_FILE = ds.get("ANNOTATION_FILE")
        self.IMAGE_DIR = ds.get("IMAGE_DIR")

        p = raw["paths"]
        self.PROJECT_ROOT = _PROJECT_ROOT
        self.MODEL_SAVE_PATH = self._abs(p["MODEL_SAVE_PATH"])
        self.RESULTS_DIR = self._abs(p["RESULTS_DIR"])
        self.PLOTS_DIR = self._abs(p["PLOTS_DIR"])
        self.PREDICTIONS_DIR = self._abs(p["PREDICTIONS_DIR"])
        self.LOG_DIR = self._abs(p["LOG_DIR"])
        self.CACHE_DIR = self._abs(p["CACHE_DIR"])
        for d in (self.MODEL_SAVE_PATH, self.RESULTS_DIR, self.PLOTS_DIR,
                  self.PREDICTIONS_DIR, self.LOG_DIR, self.CACHE_DIR):
            os.makedirs(d, exist_ok=True)

        lab = raw["labels"]
        self.CLASSES = lab["CLASSES"]
        self.CLASS_NAMES = lab["CLASS_NAMES"]
        self.NUM_CLASSES = len(self.CLASSES)

        sp = raw["split"]
        self.TRAIN_FRAC, self.VAL_FRAC, self.TEST_FRAC = sp["TRAIN_FRAC"], sp["VAL_FRAC"], sp["TEST_FRAC"]
        self.PATIENT_LEVEL_SPLIT = sp["PATIENT_LEVEL_SPLIT"]

        im = raw["image"]
        self.IMAGE_SIZE = im["IMAGE_SIZE"]
        self.NORMALIZE_MEAN, self.NORMALIZE_STD = im["NORMALIZE_MEAN"], im["NORMALIZE_STD"]

        for k, v in raw["train"].items():
            setattr(self, k, v)

        ag = raw["agent"]
        self.HIGH_CONFIDENCE_THRESHOLD = ag["HIGH_CONFIDENCE_THRESHOLD"]
        self.UNCERTAINTY_BAND = ag["UNCERTAINTY_BAND"]
        self.MIN_IMAGE_QUALITY_FOR_DIAGNOSIS = ag["MIN_IMAGE_QUALITY_FOR_DIAGNOSIS"]
        self.GOOD_IMAGE_QUALITY = ag["GOOD_IMAGE_QUALITY"]
        self.USE_LLM_FOR_REPORT = ag["USE_LLM_FOR_REPORT"]
        self.LLM_MODEL = ag["LLM_MODEL"]

        gc = raw["gradcam"]
        self.GRADCAM_METHOD = gc["METHOD"]
        self.VGG_TARGET_LAYER = gc["VGG_TARGET_LAYER"]
        self.DENSENET_TARGET_LAYER = gc["DENSENET_TARGET_LAYER"]

    def _abs(self, rel):
        return rel if os.path.isabs(rel) else os.path.join(_PROJECT_ROOT, rel)

    def validate_dataset_root(self):
        if not self.DATASET_ROOT or self.DATASET_ROOT == "PUT_YOUR_ODIR5K_PATH_HERE":
            raise ValueError(
                "\n=====================================================================\n"
                "DATASET PATH NOT CONFIGURED\n"
                "Open config.yaml and set  dataset: DATASET_ROOT: \"/path/to/ODIR-5K\"\n"
                "=====================================================================\n")
        if not os.path.isdir(self.DATASET_ROOT):
            raise FileNotFoundError(
                f"DATASET_ROOT '{self.DATASET_ROOT}' does not exist or is not a directory. Check config.yaml.")

    def set_seed(self):
        random.seed(self.RANDOM_SEED)
        np.random.seed(self.RANDOM_SEED)
        try:
            import torch
            torch.manual_seed(self.RANDOM_SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.RANDOM_SEED)
        except ImportError:
            pass

    def get_device(self):
        """CUDA if available, otherwise CPU. Never assumes a GPU."""
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load():
    if not os.path.exists(_CONFIG_PATH):
        raise FileNotFoundError(f"config.yaml not found at {_CONFIG_PATH}")
    with open(_CONFIG_PATH) as f:
        return Config(yaml.safe_load(f))


CFG = _load()
