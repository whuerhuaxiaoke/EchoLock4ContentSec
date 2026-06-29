"""Allow running echolock.experiments as a module: python -m echolock.experiments"""
from .runner import run_eval, run_batch_infer, run_train

__all__ = ["run_eval", "run_batch_infer", "run_train"]
