"""Garde Origin fail-closed pour les routes admin.

Module pur — aucune dépendance FastAPI ni httpx : importable et testable sans
dépendances de framework. La logique de décision (origine loopback ou non) est
ici ; le middleware FastAPI qui l'applique est dans `jbr_inference/serving/app.py`.

Règle : une requête est autorisée si et seulement si son en-tête `Origin` est
présent ET correspond à une origine loopback (`localhost` ou `127.0.0.1`, quel
que soit le port). Toute requête sans Origin ou avec une Origin non-loopback est
refusée 403 (fail-closed).

Cohérence CORS : ce regex est strictement plus restrictif que le `allow_origin_regex`
du `CORSMiddleware` — il accepte exactement les mêmes origines que le CORS, mais
s'applique AVANT toute I/O (pas juste aux pré-requêtes OPTIONS).
"""

from __future__ import annotations

import re

# Regex : accepte http://localhost, https://localhost, http://127.0.0.1,
# https://127.0.0.1, avec un port optionnel (:3000, :8000, etc.).
_LOOPBACK_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")


def is_loopback_origin(origin: str | None) -> bool:
    """Renvoie True si `origin` est une origine loopback valide.

    - `origin is None` → False (fail-closed : absence d'Origin refusée).
    - origine non-loopback → False.
    - origine loopback bien formée → True.
    """
    if origin is None:
        return False
    return bool(_LOOPBACK_ORIGIN_RE.match(origin))
