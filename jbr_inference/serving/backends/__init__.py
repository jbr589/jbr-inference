"""Neutral `Backend` protocol + deterministic fake backend.

Not to be confused with the `jbr_inference.backends` package (concrete GPU/NPU
adapters): this sub-package only carries the contract and the fake — the router
(`jbr_inference/serving/router.py`) never imports a concrete backend from here.
"""
