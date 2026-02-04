"""
Enhanced model prediction module with per-model prediction support.

Allows selecting specific models (ResNet-18, ResNet-50) for both
prediction and GradCAM, instead of always using ensemble.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ModelPredictor:
    """Handles predictions from individual models or ensembles."""

    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.models = {}
        self.temperatures = {}

    def add_model(self, name: str, model: nn.Module, temperature: float = 1.0):
        """Add a model to the predictor."""
        self.models[name] = model.to(self.device).eval()
        self.temperatures[name] = temperature
        logger.info(f"Added model '{name}' with T={temperature:.4f}")

    def predict_single(
        self,
        model_name: str,
        x: torch.Tensor,
        class_names: list
    ) -> Dict:
        """
        Get prediction from a single model.

        Args:
            model_name: Name of model to use
            x: Input tensor
            class_names: List of class names

        Returns:
            Dictionary with prediction results
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(self.models.keys())}")

        model = self.models[model_name]
        temperature = self.temperatures[model_name]

        with torch.inference_mode():
            logits = model(x)
            probs = torch.softmax(logits / temperature, dim=1)[0]

        probs_np = probs.cpu().numpy()
        pred_idx = int(probs_np.argmax())
        confidence = float(probs_np[pred_idx])

        # Calculate entropy for uncertainty
        entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()

        return {
            'model': model_name,
            'prediction': class_names[pred_idx],
            'confidence': confidence,
            'probabilities': {class_names[i]: float(probs_np[i]) for i in range(len(class_names))},
            'entropy': entropy,
            'temperature': temperature,
            'logits': logits.cpu().numpy().tolist(),
        }

    def predict_ensemble(
        self,
        x: torch.Tensor,
        class_names: list,
        model_names: Optional[list] = None,
        weights: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        Get ensemble prediction from multiple models.

        Args:
            x: Input tensor
            class_names: List of class names
            model_names: Models to include (default: all)
            weights: Optional weights for each model

        Returns:
            Dictionary with ensemble prediction results
        """
        if model_names is None:
            model_names = list(self.models.keys())

        # Get predictions from each model
        individual_preds = []
        for name in model_names:
            if name in self.models:
                pred = self.predict_single(name, x, class_names)
                individual_preds.append(pred)

        if not individual_preds:
            raise ValueError("No valid models found for ensemble")

        # Default uniform weights
        if weights is None:
            weights = torch.ones(len(individual_preds)) / len(individual_preds)
        elif len(weights) != len(individual_preds):
            weights = weights[:len(individual_preds)]
            weights = weights / weights.sum()

        # Combine probabilities
        all_probs = []
        for pred in individual_preds:
            probs = [pred['probabilities'][cn] for cn in class_names]
            all_probs.append(torch.tensor(probs))

        probs_tensor = torch.stack(all_probs, dim=0)
        weighted_probs = (probs_tensor * weights.view(-1, 1)).sum(dim=0)

        pred_idx = int(weighted_probs.argmax())
        confidence = float(weighted_probs[pred_idx])
        entropy = -torch.sum(weighted_probs * torch.log(weighted_probs + 1e-10)).item()

        return {
            'model': 'ensemble',
            'models_used': model_names,
            'weights': weights.tolist(),
            'prediction': class_names[pred_idx],
            'confidence': confidence,
            'probabilities': {class_names[i]: float(weighted_probs[i]) for i in range(len(class_names))},
            'entropy': entropy,
            'individual_predictions': individual_preds,
        }

    def get_model_for_cam(self, model_name: str) -> Tuple[nn.Module, str]:
        """
        Get model instance for GradCAM generation.

        Args:
            model_name: Name of model

        Returns:
            Tuple of (model, actual_model_name)
        """
        if model_name in self.models:
            return self.models[model_name], model_name

        # Fallback to first available model
        if self.models:
            fallback = list(self.models.keys())[0]
            logger.warning(f"Model '{model_name}' not found, using '{fallback}'")
            return self.models[fallback], fallback

        raise ValueError("No models available")
