#!/usr/bin/env python3
"""
Metrics Logger for AutoScanAI Training Scripts
===============================================

Provides consistent CSV-based metrics logging across all training scripts.
Writes to runs/<run_name>/metrics.csv with columns:
    epoch, train_loss, val_loss, train_acc, val_acc, lr

Usage:
    from metrics_logger import MetricsLogger

    # Initialize at start of training
    logger = MetricsLogger(run_name="resnet18_experiment1")

    # Log metrics after each epoch
    logger.log_epoch(
        epoch=1,
        train_loss=0.5,
        val_loss=0.4,
        train_acc=0.85,
        val_acc=0.88,
        lr=1e-4
    )

    # Finalize (optional, writes summary)
    logger.finalize()

Author: AutoScanAI Team
Date: February 2025
"""

import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List


class MetricsLogger:
    """
    CSV-based metrics logger for training runs.

    Writes metrics to runs/<run_name>/metrics.csv with automatic
    directory creation and header management.
    """

    COLUMNS = ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'lr']

    def __init__(
        self,
        run_name: str,
        runs_dir: Optional[Path] = None,
        extra_columns: Optional[List[str]] = None,
    ):
        """
        Initialize metrics logger.

        Args:
            run_name: Name of the training run (used as subdirectory name)
            runs_dir: Base directory for runs (default: <project_root>/runs)
            extra_columns: Additional columns to log (e.g., ['val_ece', 'val_balanced_acc'])
        """
        # Determine runs directory
        if runs_dir is None:
            # Find project root (parent of src/)
            src_dir = Path(__file__).resolve().parent
            project_root = src_dir.parent
            runs_dir = project_root / "runs"

        self.runs_dir = Path(runs_dir)
        self.run_name = run_name
        self.run_dir = self.runs_dir / run_name

        # Create run directory
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Setup columns
        self.columns = self.COLUMNS.copy()
        if extra_columns:
            self.columns.extend(extra_columns)

        # CSV file path
        self.csv_path = self.run_dir / "metrics.csv"

        # Track if header has been written
        self._header_written = self.csv_path.exists()

        # In-memory history for backward compatibility
        self.history: Dict[str, List[float]] = {col: [] for col in self.columns}

        # Metadata
        self.start_time = datetime.now()
        self.config: Optional[Dict[str, Any]] = None

        # If CSV exists, load existing data into history
        if self._header_written:
            self._load_existing_data()

    def _load_existing_data(self):
        """Load existing CSV data into history."""
        try:
            with open(self.csv_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for col in self.columns:
                        if col in row and row[col]:
                            try:
                                self.history[col].append(float(row[col]))
                            except (ValueError, TypeError):
                                pass
        except Exception:
            # If loading fails, start fresh
            self.history = {col: [] for col in self.columns}

    def set_config(self, config: Dict[str, Any]):
        """
        Store training configuration.

        Args:
            config: Dictionary of training configuration
        """
        self.config = config

        # Save config to run directory
        config_path = self.run_dir / "config.json"
        serializable_config = {}
        for k, v in config.items():
            if isinstance(v, Path):
                serializable_config[k] = str(v)
            elif hasattr(v, '__dict__'):
                serializable_config[k] = str(v)
            else:
                serializable_config[k] = v

        with open(config_path, 'w') as f:
            json.dump(serializable_config, f, indent=2)

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        lr: float,
        **extra_metrics
    ):
        """
        Log metrics for one epoch.

        Args:
            epoch: Current epoch number (1-indexed)
            train_loss: Training loss
            val_loss: Validation loss
            train_acc: Training accuracy (0-1 scale or percentage)
            val_acc: Validation accuracy (0-1 scale or percentage)
            lr: Learning rate
            **extra_metrics: Additional metrics matching extra_columns
        """
        # Normalize accuracy to 0-1 if provided as percentage
        if train_acc > 1:
            train_acc = train_acc / 100.0
        if val_acc > 1:
            val_acc = val_acc / 100.0

        # Build row
        row = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'lr': lr,
        }

        # Add extra metrics
        for key, value in extra_metrics.items():
            if key in self.columns:
                row[key] = value

        # Update in-memory history
        for col in self.columns:
            if col in row:
                self.history[col].append(row[col])

        # Write to CSV
        self._write_row(row)

    def _write_row(self, row: Dict[str, Any]):
        """Write a row to the CSV file."""
        mode = 'a' if self._header_written else 'w'

        with open(self.csv_path, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)

            if not self._header_written:
                writer.writeheader()
                self._header_written = True

            # Format values
            formatted_row = {}
            for col in self.columns:
                if col in row:
                    val = row[col]
                    if isinstance(val, float):
                        # Use appropriate precision
                        if col == 'lr':
                            formatted_row[col] = f"{val:.2e}"
                        elif col == 'epoch':
                            formatted_row[col] = int(val)
                        else:
                            formatted_row[col] = f"{val:.6f}"
                    else:
                        formatted_row[col] = val
                else:
                    formatted_row[col] = ''

            writer.writerow(formatted_row)

    def get_history(self) -> Dict[str, List[float]]:
        """
        Get training history as dictionary.

        Returns:
            Dictionary with column names as keys and lists of values
        """
        return self.history.copy()

    def get_best_epoch(self, metric: str = 'val_acc', mode: str = 'max') -> int:
        """
        Get the best epoch based on a metric.

        Args:
            metric: Metric name to use
            mode: 'max' or 'min'

        Returns:
            Best epoch number (1-indexed)
        """
        if metric not in self.history or not self.history[metric]:
            return 0

        values = self.history[metric]
        if mode == 'max':
            best_idx = max(range(len(values)), key=lambda i: values[i])
        else:
            best_idx = min(range(len(values)), key=lambda i: values[i])

        return best_idx + 1  # 1-indexed

    def finalize(self, best_metrics: Optional[Dict[str, Any]] = None):
        """
        Finalize logging and write summary.

        Args:
            best_metrics: Optional dictionary of best metrics to include in summary
        """
        end_time = datetime.now()
        duration = end_time - self.start_time

        summary = {
            'run_name': self.run_name,
            'start_time': self.start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration.total_seconds(),
            'total_epochs': len(self.history.get('epoch', [])),
            'best_epoch_by_val_acc': self.get_best_epoch('val_acc', 'max'),
            'best_epoch_by_val_loss': self.get_best_epoch('val_loss', 'min'),
        }

        # Add final metrics
        for col in self.columns:
            if col in self.history and self.history[col]:
                summary[f'final_{col}'] = self.history[col][-1]

        # Add best metrics
        if best_metrics:
            summary['best_metrics'] = best_metrics

        # Add config
        if self.config:
            summary['config'] = self.config

        # Write summary
        summary_path = self.run_dir / "summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"Training summary saved to {summary_path}")

    @property
    def csv_file(self) -> Path:
        """Get path to the metrics CSV file."""
        return self.csv_path


def create_run_name(
    backbone: str = 'resnet18',
    prefix: Optional[str] = None,
    include_timestamp: bool = True,
) -> str:
    """
    Create a standardized run name.

    Args:
        backbone: Model backbone name
        prefix: Optional prefix (e.g., 'ft' for fine-tuning)
        include_timestamp: Whether to include timestamp

    Returns:
        Run name string
    """
    parts = []

    if prefix:
        parts.append(prefix)

    parts.append(backbone)

    if include_timestamp:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        parts.append(timestamp)

    return '_'.join(parts)


# Convenience function for one-liner integration
def get_metrics_logger(
    run_name: Optional[str] = None,
    backbone: str = 'resnet18',
    prefix: Optional[str] = None,
    runs_dir: Optional[Path] = None,
    extra_columns: Optional[List[str]] = None,
) -> MetricsLogger:
    """
    Get a metrics logger with auto-generated run name if not provided.

    Args:
        run_name: Explicit run name (optional)
        backbone: Model backbone for auto-generated name
        prefix: Prefix for auto-generated name
        runs_dir: Base directory for runs
        extra_columns: Additional columns to log

    Returns:
        MetricsLogger instance
    """
    if run_name is None:
        run_name = create_run_name(backbone=backbone, prefix=prefix)

    return MetricsLogger(
        run_name=run_name,
        runs_dir=runs_dir,
        extra_columns=extra_columns,
    )
