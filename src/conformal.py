#!/usr/bin/env python3
"""
RAPS Conformal Prediction for AutoScanAI
==========================================

Implements Regularized Adaptive Prediction Sets (RAPS) for
distribution-free uncertainty quantification.

Given calibrated softmax probabilities, produces a prediction set
with coverage guarantee: P(true class in set) >= 1 - alpha.

- Singleton set  -> confident single diagnosis
- Multi-class set -> "ambiguous between X and Y"
- Empty set (rare) -> "uncertain"

Usage:
    from conformal import RAPSConformalPredictor

    predictor = RAPSConformalPredictor.from_json("models/conformal_params.json")
    result = predictor.predict(softmax_probs)
    print(result.prediction_set_names)  # ["glioma"]
    print(result.is_singleton)          # True

Author: AutoScanAI Team
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


DEFAULT_CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


@dataclass
class ConformalResult:
    """Result of RAPS conformal prediction."""

    prediction_set: List[int]
    prediction_set_names: List[str]
    set_size: int
    is_singleton: bool
    is_ambiguous: bool
    is_empty: bool
    ambiguity_description: Optional[str]
    singleton_prediction: Optional[int]
    singleton_prediction_name: Optional[str]
    conformal_scores: Dict[str, float]
    q_hat: float
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "prediction_set": self.prediction_set,
            "prediction_set_names": self.prediction_set_names,
            "set_size": self.set_size,
            "is_singleton": self.is_singleton,
            "is_ambiguous": self.is_ambiguous,
            "is_empty": self.is_empty,
            "q_hat": round(self.q_hat, 6),
            "alpha": self.alpha,
        }
        if self.ambiguity_description is not None:
            d["ambiguity_description"] = self.ambiguity_description
        if self.singleton_prediction is not None:
            d["singleton_prediction"] = self.singleton_prediction
            d["singleton_prediction_name"] = self.singleton_prediction_name
        if self.conformal_scores:
            d["conformal_scores"] = {
                k: round(v, 6) for k, v in self.conformal_scores.items()
            }
        return d


class RAPSConformalPredictor:
    """RAPS conformal predictor.

    Operates on numpy softmax probability arrays.  No model/torch dependency.

    Parameters
    ----------
    q_hat : float
        Calibrated threshold (quantile of nonconformity scores).
    alpha : float
        Target miscoverage rate (default 0.02 -> 98% coverage).
    lam : float
        Regularization strength penalizing large sets (default 0.01).
    k_reg : int
        Regularization starts after the k_reg-th class (default 1).
    class_names : list of str, optional
        Human-readable class names (default: 4 brain tumor classes).
    """

    def __init__(
        self,
        q_hat: float,
        alpha: float = 0.02,
        lam: float = 0.01,
        k_reg: int = 1,
        class_names: Optional[List[str]] = None,
        posthoc_temperature: Optional[float] = None,
    ):
        self.q_hat = q_hat
        self.alpha = alpha
        self.lam = lam
        self.k_reg = k_reg
        self.class_names = class_names or list(DEFAULT_CLASS_NAMES)
        self.posthoc_temperature = posthoc_temperature

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "RAPSConformalPredictor":
        """Load calibrated parameters from a JSON file."""
        path = Path(path)
        with open(path) as f:
            params = json.load(f)
        return cls(
            q_hat=float(params["q_hat"]),
            alpha=float(params.get("alpha", 0.02)),
            lam=float(params.get("lambda", 0.01)),
            k_reg=int(params.get("k_reg", 1)),
            class_names=params.get("class_names", None),
            posthoc_temperature=params.get("posthoc_temperature", None),
        )

    # ------------------------------------------------------------------
    # Score computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_score(
        probs: np.ndarray,
        true_class: int,
        lam: float = 0.01,
        k_reg: int = 1,
        u: Optional[float] = None,
    ) -> float:
        """Compute the RAPS nonconformity score for a single example.

        Parameters
        ----------
        probs : ndarray, shape (K,)
            Softmax probabilities (must sum to ~1).
        true_class : int
            Ground-truth class index.
        lam : float
            Regularization strength.
        k_reg : int
            Regularization starts after rank k_reg.
        u : float or None
            Uniform random in [0,1] for randomization.
            None defaults to 0.5 (deterministic).

        Returns
        -------
        float
            The RAPS nonconformity score s(x, y).
        """
        if u is None:
            u = 0.5

        K = len(probs)
        # Sort descending and track original indices
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]

        # Find 1-indexed rank of the true class
        rank = int(np.where(sorted_indices == true_class)[0][0]) + 1

        # Cumulative sum up to (rank - 1) + u * pi_(rank)
        cumsum = float(sorted_probs[: rank - 1].sum()) + u * float(sorted_probs[rank - 1])

        # Regularization penalty
        reg = lam * max(0, rank - k_reg)

        return cumsum + reg

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    @staticmethod
    def calibrate(
        probs_array: np.ndarray,
        labels: np.ndarray,
        alpha: float = 0.02,
        lam: float = 0.01,
        k_reg: int = 1,
    ) -> float:
        """Compute q_hat from calibration data.

        Parameters
        ----------
        probs_array : ndarray, shape (N, K)
            Softmax probabilities for N calibration examples.
        labels : ndarray, shape (N,)
            Ground-truth class indices.
        alpha : float
            Target miscoverage rate.

        Returns
        -------
        float
            The calibrated threshold q_hat.
        """
        n = len(labels)
        scores = np.array([
            RAPSConformalPredictor.compute_score(
                probs_array[i], int(labels[i]),
                lam=lam, k_reg=k_reg,
                u=np.random.uniform(),  # randomized for calibration
            )
            for i in range(n)
        ])

        # Conformal quantile: ceil((n+1)(1-alpha)) / n
        level = math.ceil((n + 1) * (1 - alpha)) / n
        level = min(level, 1.0)
        q_hat = float(np.quantile(scores, level, method="higher"))
        return q_hat

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def apply_posthoc_temperature(self, logits: np.ndarray) -> np.ndarray:
        """Apply post-hoc temperature scaling to logits, return softmax probs.

        If no posthoc_temperature is set, applies standard softmax (T=1).
        """
        T = self.posthoc_temperature if self.posthoc_temperature else 1.0
        scaled = logits / T
        e = np.exp(scaled - scaled.max())
        return e / e.sum()

    def predict(
        self,
        probs: np.ndarray,
        deterministic: bool = True,
    ) -> ConformalResult:
        """Build the prediction set C(x) = {y : s(x,y) <= q_hat}.

        Parameters
        ----------
        probs : ndarray, shape (K,)
            Softmax probabilities for the input.
        deterministic : bool
            If True, use u=0.5 for reproducibility.  If False, draw u~Uniform[0,1].

        Returns
        -------
        ConformalResult
        """
        K = len(probs)
        u = 0.5 if deterministic else np.random.uniform()

        # Compute score for each candidate class
        scores: Dict[str, float] = {}
        prediction_set: List[int] = []
        for y in range(K):
            s = self.compute_score(probs, y, lam=self.lam, k_reg=self.k_reg, u=u)
            name = self.class_names[y] if y < len(self.class_names) else f"class_{y}"
            scores[name] = s
            if s <= self.q_hat:
                prediction_set.append(y)

        # Sort prediction set by probability (highest first)
        prediction_set.sort(key=lambda y: -probs[y])

        set_size = len(prediction_set)
        is_singleton = set_size == 1
        is_ambiguous = set_size > 1
        is_empty = set_size == 0

        set_names = [
            self.class_names[y] if y < len(self.class_names) else f"class_{y}"
            for y in prediction_set
        ]

        # Build ambiguity description
        ambiguity_description: Optional[str] = None
        if is_ambiguous:
            if len(set_names) == 2:
                ambiguity_description = f"Ambiguous between {set_names[0]} and {set_names[1]}"
            else:
                ambiguity_description = (
                    "Ambiguous between "
                    + ", ".join(set_names[:-1])
                    + f", and {set_names[-1]}"
                )
        elif is_empty:
            ambiguity_description = "Uncertain — no confident prediction"

        singleton_pred: Optional[int] = None
        singleton_name: Optional[str] = None
        if is_singleton:
            singleton_pred = prediction_set[0]
            singleton_name = set_names[0]

        return ConformalResult(
            prediction_set=prediction_set,
            prediction_set_names=set_names,
            set_size=set_size,
            is_singleton=is_singleton,
            is_ambiguous=is_ambiguous,
            is_empty=is_empty,
            ambiguity_description=ambiguity_description,
            singleton_prediction=singleton_pred,
            singleton_prediction_name=singleton_name,
            conformal_scores=scores,
            q_hat=self.q_hat,
            alpha=self.alpha,
        )
