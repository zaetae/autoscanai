# src/transforms_extra.py
import random
import torch

class RandomGaussianNoise:
    """
    Add Gaussian noise to a tensor with probability p.
    Assumes tensor in [0,1] before Normalize.
    """
    def __init__(self, p=0.7, std=0.05):
        self.p = p
        self.std = std

    def __call__(self, tensor):
        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.std
            tensor = tensor + noise
            tensor = torch.clamp(tensor, 0.0, 1.0)
        return tensor
