"""NPU backend configuration: never hard-coded.

Driven by environment variables (prefix `JBR_NPU_`), pure dataclass (no I/O at
load time, apart from reading `os.environ`), same pattern as
`jbr_inference/backends/gpu/config.py`. Consumed both by
`jbr_inference/backends/npu/server.py` (the
OpenVINO service, native Windows today or Linux `intel_vpu` tomorrow) and by
`jbr_inference/backends/npu/adapter.py` (the httpx proxy on the serving side, BASE venv).

`device` is a **closed vocabulary** (`NPU|CPU`): a value outside the table is **never** cast
silently, it is
**WARN + fallback** to the documented default.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: Closed vocabulary of the targeted OpenVINO device; see `docs/npu/SPIKE.md` (GO verdict for
#: the NPU, CPU fallback documented as a safety net, contract unchanged). Any other env value
#: (e.g. typo "GPU", lowercase "npu") is WARN + fallback to `_DEFAULT_DEVICE`, never passed as is to
#: `openvino.Core().compile_model()`.
VALID_DEVICES = frozenset({"NPU", "CPU"})

_DEFAULT_MODEL_ID = "ner-anonymizer-fr-int8"
_DEFAULT_MODEL_DIR = "models/weights/ner-anonymizer-fr-int8"
_DEFAULT_DEVICE = "NPU"
# Portable by default: 127.0.0.1, never 0.0.0.0 (see jbr_inference/backends/npu/README.md; the
# bind
# 0.0.0.0 needed by the WSL->Windows seam is an explicit JBR_NPU_HOST override of
# the documented LAUNCH command, never a default of this module).
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8090
_DEFAULT_SEQ_LEN = 128
_DEFAULT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class NpuBackendConfig:
    """Resolved configuration of the NPU backend (OpenVINO NER/anonymisation service).

    - `model_dir`/`device`/`host`/`port`/`seq_len`: consumed by
      `jbr_inference/backends/npu/server.py` (model loading, service bind).
    - `base_url`/`request_timeout_s`: consumed by `jbr_inference/backends/npu/adapter.py` (the
    HTTP
      client that proxies to the already running service; from WSL, `base_url` points to
      the IP of the Windows gateway, never `localhost`, see `resolve_wsl_gateway_ip`).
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
        """Resolve the config from the environment (`JBR_NPU_*`), with documented defaults."""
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
    """Closed vocabulary `NPU|CPU`: outside the table => WARN + fallback to the default (never
    cast silently)."""
    if raw not in VALID_DEVICES:
        logger.warning(
            "jbr_inference.backends.npu.config: JBR_NPU_DEVICE=%r outside the closed vocabulary %s"
            " — falling back to %r",
            raw,
            sorted(VALID_DEVICES),
            _DEFAULT_DEVICE,
        )
        return _DEFAULT_DEVICE
    return raw


def resolve_wsl_gateway_ip() -> str | None:
    """Resolve the IP of the WSL default gateway (`ip route show default`).

    This is the IP through which WSL reaches the native Windows NPU service (see
    `docs/npu/SPIKE.md` §4: bind `0.0.0.0` on the Windows side, `localhost`/`127.0.0.1`
    unreachable under WSL2 NAT, measured during the feasibility study). Performs I/O
    (subprocess) and is **never** called implicitly by
    `from_env()`: it is up to the launcher (runbook, proof script) to invoke it
    explicitly and set `JBR_NPU_HOST`/`JBR_NPU_BASE_URL` with the result,
    never a hard-coded IP (it is reassigned by WSL's internal DHCP). Returns
    `None` if it cannot be resolved (no default route, command missing, non-WSL
    environment without a classic default route...).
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
