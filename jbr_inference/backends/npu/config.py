"""Configuration du backend NPU — jamais en dur.

Pilotée par variables d'environnement (préfixe `JBR_NPU_`), dataclass pur (aucune I/O au
chargement, hormis la lecture de `os.environ`) — même patron que
`jbr_inference/backends/gpu/config.py`. Consommée à la fois par
`jbr_inference/backends/npu/server.py` (le service
OpenVINO, Windows natif aujourd'hui ou Linux `intel_vpu` demain) et par
`jbr_inference/backends/npu/adapter.py` (le proxy httpx côté serving, venv de BASE).

`device` est un **vocabulaire fermé** (`NPU|CPU`) : une valeur hors table n'est **jamais** castée
en silence, elle est
**WARN + repliée** sur le défaut documenté.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: Vocabulaire fermé du device OpenVINO ciblé — cf. `docs/npu/SPIKE.md` (verdict GO NPU, repli CPU
#: documenté en filet, contrat inchangé). Toute autre valeur d'env (ex. typo "GPU", "npu"
#: minuscule) est WARN + repliée sur `_DEFAULT_DEVICE`, jamais propagée telle quelle à
#: `openvino.Core().compile_model()`.
VALID_DEVICES = frozenset({"NPU", "CPU"})

_DEFAULT_MODEL_ID = "ner-anonymizer-fr-int8"
_DEFAULT_MODEL_DIR = "models/weights/ner-anonymizer-fr-int8"
_DEFAULT_DEVICE = "NPU"
# Portable par défaut : 127.0.0.1, jamais 0.0.0.0 (cf. jbr_inference/backends/npu/README.md — le
# bind
# 0.0.0.0 nécessaire à la couture WSL->Windows est un override explicite JBR_NPU_HOST de
# la commande de LANCEMENT documentée, jamais un défaut de ce module).
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8090
_DEFAULT_SEQ_LEN = 128
_DEFAULT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class NpuBackendConfig:
    """Configuration résolue du backend NPU (service OpenVINO NER/anonymisation).

    - `model_dir`/`device`/`host`/`port`/`seq_len` : consommés par
      `jbr_inference/backends/npu/server.py` (chargement du modèle, bind du service).
    - `base_url`/`request_timeout_s` : consommés par `jbr_inference/backends/npu/adapter.py` (le
    client
      HTTP qui proxifie vers le service déjà lancé — depuis WSL, `base_url` pointe sur
      l'IP de la passerelle Windows, jamais `localhost`, cf. `resolve_wsl_gateway_ip`).
    """

    model_id: str
    model_dir: str
    device: str
    host: str
    port: int
    seq_len: int
    base_url: str
    request_timeout_s: float

    @classmethod
    def from_env(cls) -> NpuBackendConfig:
        """Résout la config depuis l'environnement (`JBR_NPU_*`), défauts documentés."""
        host = os.environ.get("JBR_NPU_HOST", _DEFAULT_HOST)
        port = int(os.environ.get("JBR_NPU_PORT", str(_DEFAULT_PORT)))
        base_url = os.environ.get("JBR_NPU_BASE_URL", f"http://{host}:{port}")
        device = _validate_device(os.environ.get("JBR_NPU_DEVICE", _DEFAULT_DEVICE))
        return cls(
            model_id=os.environ.get("JBR_NPU_MODEL_ID", _DEFAULT_MODEL_ID),
            model_dir=os.environ.get("JBR_NPU_MODEL_DIR", _DEFAULT_MODEL_DIR),
            device=device,
            host=host,
            port=port,
            seq_len=int(os.environ.get("JBR_NPU_SEQ_LEN", str(_DEFAULT_SEQ_LEN))),
            base_url=base_url,
            request_timeout_s=float(os.environ.get("JBR_NPU_TIMEOUT_S", str(_DEFAULT_TIMEOUT_S))),
        )


def _validate_device(raw: str) -> str:
    """Vocabulaire fermé `NPU|CPU` : hors table => WARN + repli sur le défaut (jamais
    castée en silence)."""
    if raw not in VALID_DEVICES:
        logger.warning(
            "jbr_inference.backends.npu.config: JBR_NPU_DEVICE=%r hors vocabulaire fermé %s"
            " — repli sur %r",
            raw,
            sorted(VALID_DEVICES),
            _DEFAULT_DEVICE,
        )
        return _DEFAULT_DEVICE
    return raw


def resolve_wsl_gateway_ip() -> str | None:
    """Résout l'IP de la passerelle par défaut WSL (`ip route show default`).

    C'est l'IP par laquelle WSL joint le service NPU Windows natif (cf. `docs/npu/SPIKE.md` §4 :
    bind `0.0.0.0` côté Windows, `localhost`/`127.0.0.1` injoignables en NAT WSL2 —
    mesuré lors de l'étude de faisabilité). Fait un I/O (subprocess) — **jamais** appelée
    implicitement par
    `from_env()` : c'est au lanceur (runbook, script de preuve) de l'invoquer
    explicitement et de positionner `JBR_NPU_HOST`/`JBR_NPU_BASE_URL` avec le résultat,
    jamais une IP codée en dur (elle est réattribuée par DHCP interne WSL). Renvoie
    `None` si non résolvable (pas de route par défaut, commande absente, environnement
    non-WSL sans route par défaut classique...).
    """
    try:
        output = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    parts = output.split()
    if "via" in parts:
        return parts[parts.index("via") + 1]
    return None
