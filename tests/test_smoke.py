"""Test de fumée : le paquet `jbr_inference` s'importe et pytest tourne."""

import jbr_inference.serving as serving


def test_smoke() -> None:
    assert True


def test_serving_package_importable() -> None:
    assert serving is not None
