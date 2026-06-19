import glob
import logging
import os
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def cleanup_log_dir(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    files = glob.glob(os.path.join(log_dir, "*.monitor.csv"))
    for f in files:
        try:
            os.remove(f)
        except OSError as e:
            logger.warning("Failed to remove monitor file %s: %s", f, e)
