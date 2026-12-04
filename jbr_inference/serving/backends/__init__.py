"""Protocole `Backend` neutre + backend fake déterministe.

Ne pas confondre avec le paquet `jbr_inference.backends` (adaptateurs GPU/NPU
concrets) : ce sous-paquet ne porte que le contrat et le fake — le routeur
(`jbr_inference/serving/router.py`) n'importe jamais un backend concret d'ici.
"""
