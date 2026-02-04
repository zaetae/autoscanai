"""
Confidence Improvement Module
=============================

Implements multiple mechanisms to improve prediction confidence and reliability:

1. Test-Time Augmentation (TTA) - Run inference on augmented versions
2. Monte Carlo Dropout - Multiple forward passes with dropout for uncertainty
3. Multi-Slice Voting - Aggregate predictions across slices
4. Ensemble Consensus - Combine multiple models
5. Confidence Calibration - Post-hoc probability adjustment

Usage:
    from src.confidence_improvement import EnhancedPredictor

    predictor = EnhancedPredictor(models={'resnet18': model1, 'resnet50': model2})
    result = predictor.predict_enhanced(image, methods=['tta', 'mc_dropout', 'ensemble'])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Class names
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


@dataclass
class EnhancedPredictionResult:
    """Result from enhanced prediction with confidence metrics."""
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    entropy: float

    # Enhancement details
    method_used: List[str] = field(default_factory=list)
    tta_variance: Optional[float] = None
    mc_dropout_variance: Optional[float] = None
    ensemble_agreement: Optional[float] = None
    slice_agreement: Optional[float] = None

    # Reliability assessment
    reliability_score: float = 0.0
    reliability_label: str = "unknown"
    improvement_over_baseline: Optional[float] = None

    # Raw details for debugging
    details: Dict = field(default_factory=dict)


class TestTimeAugmentation:
    """
    Test-Time Augmentation (TTA)

    Runs inference on multiple augmented versions of the input
    and aggregates predictions for more robust results.
    """

    def __init__(
        self,
        transforms: Optional[List[Callable]] = None,
        n_augmentations: int = 8,
        aggregation: str = 'mean',  # 'mean', 'max', 'geometric_mean'
    ):
        self.n_augmentations = n_augmentations
        self.aggregation = aggregation

        # Default augmentations for medical images
        if transforms is None:
            self.transforms = self._get_default_transforms()
        else:
            self.transforms = transforms

    def _get_default_transforms(self) -> List[Callable]:
        """Get default augmentation transforms suitable for MRI."""
        transforms = []

        # Original (identity)
        transforms.append(lambda x: x)

        # Horizontal flip
        transforms.append(lambda x: torch.flip(x, dims=[-1]))

        # Vertical flip
        transforms.append(lambda x: torch.flip(x, dims=[-2]))

        # 90 degree rotations
        transforms.append(lambda x: torch.rot90(x, k=1, dims=[-2, -1]))
        transforms.append(lambda x: torch.rot90(x, k=2, dims=[-2, -1]))
        transforms.append(lambda x: torch.rot90(x, k=3, dims=[-2, -1]))

        # Slight brightness variations
        transforms.append(lambda x: x * 0.95)
        transforms.append(lambda x: x * 1.05)

        return transforms

    def __call__(
        self,
        model: nn.Module,
        image: torch.Tensor,
        device: torch.device = torch.device('cpu'),
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Run TTA on input image.

        Args:
            model: PyTorch model
            image: Input tensor [B, C, H, W]
            device: Device to run on

        Returns:
            (aggregated_probs, details_dict)
        """
        model.eval()
        all_probs = []

        with torch.no_grad():
            for i, transform in enumerate(self.transforms[:self.n_augmentations]):
                # Apply augmentation
                aug_image = transform(image.clone())

                # Get prediction
                logits = model(aug_image.to(device))
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu())

        # Stack all predictions
        all_probs = torch.stack(all_probs, dim=0)  # [N_aug, B, C]

        # Aggregate
        if self.aggregation == 'mean':
            aggregated = all_probs.mean(dim=0)
        elif self.aggregation == 'geometric_mean':
            aggregated = torch.exp(torch.log(all_probs + 1e-10).mean(dim=0))
            aggregated = aggregated / aggregated.sum(dim=1, keepdim=True)
        elif self.aggregation == 'max':
            aggregated = all_probs.max(dim=0)[0]
        else:
            aggregated = all_probs.mean(dim=0)

        # Compute variance as uncertainty measure
        variance = all_probs.var(dim=0).mean().item()

        details = {
            'n_augmentations': len(all_probs),
            'aggregation': self.aggregation,
            'variance': variance,
            'all_predictions': [CLASS_NAMES[p.argmax().item()] for p in all_probs[:, 0]],
            'prediction_agreement': self._compute_agreement(all_probs),
        }

        return aggregated, details

    def _compute_agreement(self, all_probs: torch.Tensor) -> float:
        """Compute agreement ratio among augmented predictions."""
        predictions = all_probs[:, 0].argmax(dim=1)  # [N_aug]
        mode = predictions.mode()[0]
        agreement = (predictions == mode).float().mean().item()
        return agreement


class MonteCarloDropout:
    """
    Monte Carlo Dropout for Uncertainty Estimation

    Runs multiple forward passes with dropout enabled to estimate
    predictive uncertainty.
    """

    def __init__(
        self,
        n_samples: int = 30,
        dropout_rate: Optional[float] = None,  # Use model's dropout if None
    ):
        self.n_samples = n_samples
        self.dropout_rate = dropout_rate

    def _enable_dropout(self, model: nn.Module):
        """Enable dropout layers for MC sampling."""
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def __call__(
        self,
        model: nn.Module,
        image: torch.Tensor,
        device: torch.device = torch.device('cpu'),
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Run MC Dropout inference.

        Args:
            model: PyTorch model (must have dropout layers)
            image: Input tensor [B, C, H, W]
            device: Device to run on

        Returns:
            (mean_probs, details_dict)
        """
        # Enable dropout for sampling
        model.eval()
        self._enable_dropout(model)

        all_probs = []

        with torch.no_grad():
            for _ in range(self.n_samples):
                logits = model(image.to(device))
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu())

        # Restore eval mode
        model.eval()

        # Stack predictions
        all_probs = torch.stack(all_probs, dim=0)  # [N_samples, B, C]

        # Compute mean and uncertainty
        mean_probs = all_probs.mean(dim=0)
        std_probs = all_probs.std(dim=0)
        variance = std_probs.mean().item()

        # Predictive entropy
        predictive_entropy = -torch.sum(
            mean_probs * torch.log(mean_probs + 1e-10), dim=1
        ).mean().item()

        # Mutual information (epistemic uncertainty)
        expected_entropy = -torch.sum(
            all_probs * torch.log(all_probs + 1e-10), dim=2
        ).mean(dim=0).mean().item()
        mutual_info = predictive_entropy - expected_entropy

        details = {
            'n_samples': self.n_samples,
            'variance': variance,
            'predictive_entropy': predictive_entropy,
            'mutual_information': mutual_info,  # Epistemic uncertainty
            'aleatoric_uncertainty': expected_entropy,
            'epistemic_uncertainty': mutual_info,
            'std_per_class': {
                CLASS_NAMES[i]: std_probs[0, i].item()
                for i in range(len(CLASS_NAMES))
            },
        }

        return mean_probs, details


class EnsembleConsensus:
    """
    Ensemble Consensus from Multiple Models

    Combines predictions from multiple models using various
    consensus strategies.
    """

    def __init__(
        self,
        consensus_mode: str = 'average',  # 'average', 'weighted', 'voting', 'max_confidence'
        weights: Optional[Dict[str, float]] = None,
    ):
        self.consensus_mode = consensus_mode
        self.weights = weights or {}

    def __call__(
        self,
        models: Dict[str, nn.Module],
        image: torch.Tensor,
        device: torch.device = torch.device('cpu'),
        temperatures: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Run ensemble prediction.

        Args:
            models: Dict of model_name -> model
            image: Input tensor
            device: Device to run on
            temperatures: Optional temperature scaling per model

        Returns:
            (consensus_probs, details_dict)
        """
        temperatures = temperatures or {}
        all_probs = {}
        all_predictions = {}

        with torch.no_grad():
            for name, model in models.items():
                model.eval()
                logits = model(image.to(device))

                # Apply temperature scaling
                T = temperatures.get(name, 1.0)
                probs = F.softmax(logits / T, dim=1)
                all_probs[name] = probs.cpu()
                all_predictions[name] = CLASS_NAMES[probs.argmax(dim=1).item()]

        # Stack probabilities
        prob_stack = torch.stack(list(all_probs.values()), dim=0)

        # Apply consensus
        if self.consensus_mode == 'average':
            consensus = prob_stack.mean(dim=0)

        elif self.consensus_mode == 'weighted':
            weights = torch.tensor([
                self.weights.get(name, 1.0) for name in models.keys()
            ]).view(-1, 1, 1)
            weights = weights / weights.sum()
            consensus = (prob_stack * weights).sum(dim=0)

        elif self.consensus_mode == 'voting':
            # Hard voting
            votes = prob_stack.argmax(dim=2)  # [N_models, B]
            consensus = torch.zeros_like(prob_stack[0])
            for i in range(prob_stack.shape[0]):
                for b in range(prob_stack.shape[1]):
                    consensus[b, votes[i, b]] += 1
            consensus = consensus / prob_stack.shape[0]

        elif self.consensus_mode == 'max_confidence':
            # Take prediction from most confident model
            max_confs = prob_stack.max(dim=2)[0]  # [N_models, B]
            best_model_idx = max_confs.argmax(dim=0)  # [B]
            consensus = prob_stack[best_model_idx, torch.arange(prob_stack.shape[1])]

        else:
            consensus = prob_stack.mean(dim=0)

        # Compute agreement
        predictions = [p.argmax().item() for p in prob_stack[:, 0]]
        unique_preds = len(set(predictions))
        agreement = 1.0 if unique_preds == 1 else 1.0 / unique_preds

        # Variance across models
        variance = prob_stack.var(dim=0).mean().item()

        details = {
            'n_models': len(models),
            'model_names': list(models.keys()),
            'consensus_mode': self.consensus_mode,
            'individual_predictions': all_predictions,
            'individual_confidences': {
                name: probs.max().item() for name, probs in all_probs.items()
            },
            'agreement': agreement,
            'variance': variance,
            'unanimous': unique_preds == 1,
        }

        return consensus, details


class MultiSliceVoting:
    """
    Multi-Slice Voting for 3D Volumes

    Aggregates predictions across multiple slices for more
    robust classification.
    """

    def __init__(
        self,
        voting_mode: str = 'weighted',  # 'uniform', 'weighted', 'confidence_weighted'
        min_slices: int = 3,
        slice_selection: str = 'center',  # 'center', 'all', 'high_content'
    ):
        self.voting_mode = voting_mode
        self.min_slices = min_slices
        self.slice_selection = slice_selection

    def _select_slices(
        self,
        volume: np.ndarray,
        n_slices: int = 5,
    ) -> List[int]:
        """Select informative slices from volume."""
        n_total = volume.shape[0]

        if self.slice_selection == 'center':
            # Select slices around center
            center = n_total // 2
            half = n_slices // 2
            indices = list(range(max(0, center - half), min(n_total, center + half + 1)))

        elif self.slice_selection == 'high_content':
            # Select slices with highest content (non-zero pixels)
            content_scores = [(i, (volume[i] > 0.1).sum()) for i in range(n_total)]
            content_scores.sort(key=lambda x: x[1], reverse=True)
            indices = [x[0] for x in content_scores[:n_slices]]
            indices.sort()

        else:  # 'all'
            # Uniform sampling
            step = max(1, n_total // n_slices)
            indices = list(range(0, n_total, step))[:n_slices]

        return indices

    def __call__(
        self,
        model: nn.Module,
        slices: List[torch.Tensor],
        device: torch.device = torch.device('cpu'),
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Run multi-slice voting.

        Args:
            model: PyTorch model
            slices: List of slice tensors [C, H, W] each
            device: Device to run on

        Returns:
            (aggregated_probs, details_dict)
        """
        model.eval()
        all_probs = []
        all_confidences = []

        with torch.no_grad():
            for slice_tensor in slices:
                if slice_tensor.dim() == 3:
                    slice_tensor = slice_tensor.unsqueeze(0)  # Add batch dim

                logits = model(slice_tensor.to(device))
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu())
                all_confidences.append(probs.max().item())

        # Stack
        all_probs = torch.stack(all_probs, dim=0)  # [N_slices, 1, C]

        # Aggregate based on voting mode
        if self.voting_mode == 'uniform':
            aggregated = all_probs.mean(dim=0)

        elif self.voting_mode == 'weighted':
            # Weight by slice position (center slices more important)
            n = len(slices)
            weights = torch.tensor([
                1.0 - abs(i - n/2) / (n/2) for i in range(n)
            ]).view(-1, 1, 1)
            weights = weights / weights.sum()
            aggregated = (all_probs * weights).sum(dim=0)

        elif self.voting_mode == 'confidence_weighted':
            # Weight by prediction confidence
            weights = torch.tensor(all_confidences).view(-1, 1, 1)
            weights = weights / weights.sum()
            aggregated = (all_probs * weights).sum(dim=0)

        else:
            aggregated = all_probs.mean(dim=0)

        # Compute agreement
        predictions = all_probs[:, 0].argmax(dim=1)
        mode_pred = predictions.mode()[0]
        agreement = (predictions == mode_pred).float().mean().item()

        details = {
            'n_slices': len(slices),
            'voting_mode': self.voting_mode,
            'slice_predictions': [CLASS_NAMES[p.item()] for p in predictions],
            'slice_confidences': all_confidences,
            'agreement': agreement,
            'variance': all_probs.var(dim=0).mean().item(),
        }

        return aggregated.squeeze(0), details


class EnhancedPredictor:
    """
    Main class combining all confidence improvement techniques.

    Usage:
        predictor = EnhancedPredictor(
            models={'resnet18': model1, 'resnet50': model2},
            device='cuda'
        )
        result = predictor.predict_enhanced(
            image,
            methods=['tta', 'mc_dropout', 'ensemble']
        )
    """

    def __init__(
        self,
        models: Dict[str, nn.Module],
        device: Union[str, torch.device] = 'cpu',
        temperatures: Optional[Dict[str, float]] = None,
        tta_config: Optional[Dict] = None,
        mc_dropout_config: Optional[Dict] = None,
        ensemble_config: Optional[Dict] = None,
    ):
        self.models = models
        self.device = torch.device(device)
        self.temperatures = temperatures or {}

        # Initialize improvement modules
        self.tta = TestTimeAugmentation(**(tta_config or {}))
        self.mc_dropout = MonteCarloDropout(**(mc_dropout_config or {}))
        self.ensemble = EnsembleConsensus(**(ensemble_config or {}))

        # Move models to device
        for model in self.models.values():
            model.to(self.device)
            model.eval()

    def predict_baseline(
        self,
        image: torch.Tensor,
        model_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """Get baseline prediction from single model."""
        if model_name is None:
            model_name = list(self.models.keys())[0]

        model = self.models[model_name]
        T = self.temperatures.get(model_name, 1.0)

        with torch.no_grad():
            logits = model(image.to(self.device))
            probs = F.softmax(logits / T, dim=1)

        return probs.cpu(), {'model': model_name, 'temperature': T}

    def predict_enhanced(
        self,
        image: torch.Tensor,
        methods: List[str] = None,
        return_all_details: bool = False,
    ) -> EnhancedPredictionResult:
        """
        Run enhanced prediction with multiple improvement methods.

        Args:
            image: Input tensor [B, C, H, W] or [C, H, W]
            methods: List of methods to use:
                - 'tta': Test-Time Augmentation
                - 'mc_dropout': Monte Carlo Dropout
                - 'ensemble': Ensemble Consensus
                - 'all': Use all methods
            return_all_details: Include detailed breakdowns

        Returns:
            EnhancedPredictionResult with improved confidence
        """
        if methods is None:
            methods = ['tta', 'ensemble']

        if 'all' in methods:
            methods = ['tta', 'mc_dropout', 'ensemble']

        # Ensure batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)

        # Get baseline prediction
        baseline_probs, baseline_details = self.predict_baseline(image)
        baseline_conf = baseline_probs.max().item()
        baseline_pred = CLASS_NAMES[baseline_probs.argmax().item()]

        # Collect all probabilities for final aggregation
        all_method_probs = [baseline_probs]
        method_details = {'baseline': baseline_details}
        methods_used = ['baseline']

        # Run requested methods
        if 'tta' in methods:
            primary_model = list(self.models.values())[0]
            tta_probs, tta_details = self.tta(primary_model, image, self.device)
            all_method_probs.append(tta_probs)
            method_details['tta'] = tta_details
            methods_used.append('tta')

        if 'mc_dropout' in methods:
            primary_model = list(self.models.values())[0]
            mc_probs, mc_details = self.mc_dropout(primary_model, image, self.device)
            all_method_probs.append(mc_probs)
            method_details['mc_dropout'] = mc_details
            methods_used.append('mc_dropout')

        if 'ensemble' in methods and len(self.models) > 1:
            ens_probs, ens_details = self.ensemble(
                self.models, image, self.device, self.temperatures
            )
            all_method_probs.append(ens_probs)
            method_details['ensemble'] = ens_details
            methods_used.append('ensemble')

        # Final aggregation - weighted average of all methods
        all_probs = torch.stack(all_method_probs, dim=0)
        final_probs = all_probs.mean(dim=0).squeeze(0)

        # Compute final metrics
        prediction = CLASS_NAMES[final_probs.argmax().item()]
        confidence = final_probs.max().item()
        entropy = -torch.sum(final_probs * torch.log(final_probs + 1e-10)).item()

        # Probabilities dict
        probabilities = {
            CLASS_NAMES[i]: final_probs[i].item()
            for i in range(len(CLASS_NAMES))
        }

        # Compute reliability score (0-1)
        reliability_score = self._compute_reliability_score(
            confidence, entropy, method_details
        )
        reliability_label = self._get_reliability_label(reliability_score)

        # Build result
        result = EnhancedPredictionResult(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            entropy=entropy,
            method_used=methods_used,
            reliability_score=reliability_score,
            reliability_label=reliability_label,
            improvement_over_baseline=confidence - baseline_conf,
        )

        # Add method-specific metrics
        if 'tta' in method_details:
            result.tta_variance = method_details['tta'].get('variance')
        if 'mc_dropout' in method_details:
            result.mc_dropout_variance = method_details['mc_dropout'].get('variance')
        if 'ensemble' in method_details:
            result.ensemble_agreement = method_details['ensemble'].get('agreement')

        if return_all_details:
            result.details = method_details

        return result

    def _compute_reliability_score(
        self,
        confidence: float,
        entropy: float,
        method_details: Dict,
    ) -> float:
        """Compute overall reliability score (0-1)."""
        score = 0.0
        weights_sum = 0.0

        # Confidence contribution (weight: 0.4)
        conf_score = min(1.0, confidence / 0.9)  # Normalized to 0.9 threshold
        score += 0.4 * conf_score
        weights_sum += 0.4

        # Low entropy is good (weight: 0.2)
        max_entropy = np.log(len(CLASS_NAMES))
        entropy_score = 1.0 - min(1.0, entropy / max_entropy)
        score += 0.2 * entropy_score
        weights_sum += 0.2

        # TTA agreement (weight: 0.15)
        if 'tta' in method_details:
            tta_agreement = method_details['tta'].get('prediction_agreement', 0.5)
            score += 0.15 * tta_agreement
            weights_sum += 0.15

        # MC Dropout low variance (weight: 0.1)
        if 'mc_dropout' in method_details:
            mc_var = method_details['mc_dropout'].get('variance', 0.1)
            mc_score = 1.0 - min(1.0, mc_var / 0.1)
            score += 0.1 * mc_score
            weights_sum += 0.1

        # Ensemble agreement (weight: 0.15)
        if 'ensemble' in method_details:
            ens_agreement = method_details['ensemble'].get('agreement', 0.5)
            score += 0.15 * ens_agreement
            weights_sum += 0.15

        return score / weights_sum if weights_sum > 0 else 0.5

    def _get_reliability_label(self, score: float) -> str:
        """Convert reliability score to label."""
        if score >= 0.85:
            return "high"
        elif score >= 0.65:
            return "moderate"
        elif score >= 0.45:
            return "low"
        else:
            return "unreliable"


# Convenience function for quick enhancement
def enhance_prediction(
    model: nn.Module,
    image: torch.Tensor,
    device: str = 'cpu',
    use_tta: bool = True,
    use_mc_dropout: bool = True,
    n_tta: int = 8,
    n_mc_samples: int = 20,
) -> EnhancedPredictionResult:
    """
    Quick function to enhance a single prediction.

    Args:
        model: PyTorch model
        image: Input tensor
        device: Device to use
        use_tta: Enable test-time augmentation
        use_mc_dropout: Enable MC dropout
        n_tta: Number of TTA augmentations
        n_mc_samples: Number of MC dropout samples

    Returns:
        EnhancedPredictionResult
    """
    predictor = EnhancedPredictor(
        models={'primary': model},
        device=device,
        tta_config={'n_augmentations': n_tta},
        mc_dropout_config={'n_samples': n_mc_samples},
    )

    methods = []
    if use_tta:
        methods.append('tta')
    if use_mc_dropout:
        methods.append('mc_dropout')

    return predictor.predict_enhanced(image, methods=methods)


if __name__ == '__main__':
    # Demo/test
    print("Confidence Improvement Module")
    print("=" * 50)
    print("\nAvailable methods:")
    print("  - TestTimeAugmentation: Multiple augmented inferences")
    print("  - MonteCarloDropout: Uncertainty via dropout sampling")
    print("  - EnsembleConsensus: Multi-model voting")
    print("  - MultiSliceVoting: 3D volume aggregation")
    print("  - EnhancedPredictor: Combined approach")
