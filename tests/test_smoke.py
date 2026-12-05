"""Smoke test: the `jbr_inference` package imports and pytest runs."""

import jbr_inference.serving as serving


def test_smoke() -> None:
    assert True


def test_serving_package_importable() -> None:
    assert serving is not None
