# Spike — NPU environment: driver / OpenVINO / WSL↔Windows localhost seam

Date: 2026-07-21. Bounded spike (feasibility study, no production code).

## Verdict

**GO NPU.** The spike's 3 criteria are verified by the facts captured below:

1. `"NPU"` enumerated by OpenVINO on native Windows — **OK**.
2. Real inference, static shape `seq_len=128`, run on the `NPU` device (not a silent CPU
   fallback) — **OK**.
3. Native Windows HTTP service reachable from WSL — **OK**, through a specific mechanism (default
   gateway IP + `0.0.0.0` bind, **not** `localhost`/`127.0.0.1`) documented at length
   below.

**Device chosen for the backend: `NPU`** (`Intel(R) AI Boost`). The `CPU` fallback (same contract,
`device="CPU"` in config) remains documented at the end of the report as a safety net, not activated.

## 1. NPU driver (native Windows)

```
$ powershell.exe -Command "Get-PnpDevice -PresentOnly | Where-Object {$_.FriendlyName -match 'NPU|AI Boost'} | Format-List FriendlyName,Status,DriverVersion,InstanceId"

FriendlyName : Intel(R) AI Boost
Status       : OK
InstanceId   : PCI\VEN_8086&DEV_AD1D&…   (instance identifier omitted)
```

The `DriverVersion` field of `Get-PnpDevice` is not populated for this device; version
obtained via `Get-PnpDeviceProperty`:

```
$ powershell.exe -Command "Get-PnpDevice -PresentOnly | Where-Object {$_.FriendlyName -match 'AI Boost'} | Get-PnpDeviceProperty -KeyName 'DEVPKEY_Device_DriverVersion','DEVPKEY_Device_DriverDate' | Select-Object KeyName,Data"

DEVPKEY_Device_DriverVersion  32.0.100.4239
DEVPKEY_Device_DriverDate     05/08/2025 02:00:00
```

- **NPU driver**: `32.0.100.4239` (2025-05-08), status `OK`.
- **Windows**: build `10.0.26200.8875` (`[System.Environment]::OSVersion.Version` →
  `10.0.26200.0`). `Get-ComputerInfo -Property WindowsProductName` returns `"Windows 10 Pro"` —
  a known inconsistency of the legacy registry field on recent Windows 11 builds (build
  26200 belongs to a Windows 11 branch), with no impact on the spike.

## 2. OpenVINO on native Windows

**Windows Python**: Python 3.13 (`py -3.13` launcher) already present (`python 3.13.3`), no installation
needed (`winget` not used — no UAC elevation prerequisite encountered). `py -0p` also
lists Python 3.14 (not used, OpenVINO wheel targeted at `cp313`).

**User venv** (never a machine/admin install), under `<WIN_HOME>/jbr-npu-spike/.venv`
(`%USERPROFILE%\jbr-npu-spike\.venv` on the Windows side; `<WIN_HOME>` = this home directory seen
from WSL, found via `cmd.exe /c "echo %USERPROFILE%"`):

```
$ powershell.exe -Command "py -3.13 -m venv %USERPROFILE%\jbr-npu-spike\.venv"
$ powershell.exe -Command "%USERPROFILE%\jbr-npu-spike\.venv\Scripts\python.exe -m pip install --upgrade pip openvino"
...
Successfully installed numpy-2.4.6 openvino-2026.2.1 openvino-telemetry-2025.2.0 pip-26.1.2
```

- **OpenVINO**: `2026.2.1` (`ov.get_version()` → `2026.2.1-21919-ede283a88e3-releases/2026/2`).
- `cp313-win_amd64` wheel available directly on PyPI, no Python version fallback required.

**`available_devices`**:

```
$ powershell.exe -Command "...python.exe -c \"import openvino as ov; core = ov.Core(); print(core.available_devices); ...\""

available_devices: ['CPU', 'GPU.0', 'GPU.1', 'NPU']
CPU   -> Intel(R) Core(TM) Ultra 7 265K
GPU.0 -> Intel(R) Graphics (iGPU)
GPU.1 -> NVIDIA GeForce RTX 3060 (dGPU)
NPU   -> Intel(R) AI Boost
```

`"NPU"` is indeed enumerated, its full name consistent with the physical device confirmed in §1.

## 3. Real NPU inference, static shape `seq_len=128`

Throwaway script (removed in 0.1.1, still readable in the `v0.1.0` tag): `spike_probe_static_seqlen128.py`. It built a small in-memory
graph (`f32[1,128]` parameter → `MatMul` with constant `[128,32]` weights → `Add` bias → `Softmax`),
compiled **directly** with `core.compile_model(model, "NPU")` (explicit device, not `"AUTO"` —
OpenVINO cannot silently redirect to CPU on an explicit device name: either `NPU`
compiles and runs, or the call raises an exception).

```
$ powershell.exe -Command "...python.exe %USERPROFILE%\jbr-npu-spike\probe_npu.py"

available_devices: ['CPU', 'GPU.0', 'GPU.1', 'NPU']
CPU   -> Intel(R) Core(TM) Ultra 7 265K
GPU.0 -> Intel(R) Graphics (iGPU)
GPU.1 -> NVIDIA GeForce RTX 3060 (dGPU)
NPU   -> Intel(R) AI Boost
--- device=NPU ---
compile OK en 0.177s sur NPU
infer OK en 0.2779s — output.shape=(1, 32) dtype=float32
output.sum=1.000437 (softmax => attendu ~1.0)
OK: NPU a bien execute l'inference (pas un repli silencieux).
EXIT CODE: 0
```

Compilation and inference succeeded on the `NPU` device, `softmax` output consistent (sum ≈ 1.0,
`1e-3` float tolerance met in the script). Strictly static input shape
`[1, 128]` — no implicit CPU fallback possible given the explicit device requested.

## 4. Windows ↔ WSL localhost seam

**WSL network environment observed**:

```
$ cat /etc/wsl.conf
[boot]
systemd=true
[user]
default=<USER>

$ powershell.exe -Command "Test-Path $env:USERPROFILE\.wslconfig"  → False (no .wslconfig)
$ powershell.exe -Command "wsl --version"
Version WSL : 2.6.3.0 · noyau 6.6.87.2-1 · Windows 10.0.26200.8875

$ ip route show default
default via 192.0.2.1 dev eth0 proto kernel
```

No `networkingMode=mirrored` configured (no `.wslconfig`) ⇒ **WSL2 runs in classic
NAT mode**. Empirical confirmation (native Windows HTTP server `python -m http.server`, marker
content `npu-spike-http-ok`):

| Target tested from WSL                              | Result                          |
|-------------------------------------------------------|------------------------------------|
| `curl http://localhost:18090/probe.txt`               | **failure** — `Couldn't connect` (7) |
| `curl http://127.0.0.1:18090/probe.txt`                | **failure** — `Couldn't connect` (7) |
| `curl http://192.0.2.1:18090/probe.txt` (`0.0.0.0` bind on the Windows side) | **OK — HTTP 200**, body `npu-spike-http-ok` |
| `curl http://192.0.2.1:18091/probe.txt` (`127.0.0.1` bind on the Windows side) | **failure** — timeout (28) |

`192.0.2.1` = IP of the WSL default gateway, extracted dynamically from
`ip route show default | awk '{print $3}'` — **do not hard-code it**, it is reassigned by
WSL's internal DHCP and may change between restarts/reboots. Side check: the nameserver in
`/etc/resolv.conf` (`192.0.2.254`) is **not** equal to the gateway IP on this
WSL installation — do not use `resolv.conf` as a shortcut to find the host IP, only
`ip route show default` is reliable here.

**Mechanism chosen**:
- The Windows NPU service **must bind `0.0.0.0`** (all interfaces), not `127.0.0.1` — a strict
  loopback bind is **unreachable** from WSL in NAT mode (proven above), whatever
  IP is used on the WSL side.
- The WSL client (`jbr_inference/serving/` layer) must resolve the host IP **dynamically** at start-up via
  `ip route show default` (or a programmatic equivalent — `python -c "import subprocess; ..."` or
  reading `/proc/net/route`), **never** `localhost`/`127.0.0.1` nor a hard-coded IP.
- Alternative not chosen here: enabling the **`mirrored` network mode** (`.wslconfig` +
  `networkingMode=mirrored`, then `wsl --shutdown`) would unify the network space and allow a
  true loopback bind on `127.0.0.1` reachable from WSL — **not tested in this spike**: it requires a
  full WSL restart (disruptive for open WSL terminals), and is outside the bounded scope. To be
  evaluated as later hardening if the `0.0.0.0` exposure is a concern (see the security note below).

**Security note (implication of the `0.0.0.0` bind)**: binding to `0.0.0.0` makes the service reachable
not only from WSL but from **every network interface of the machine** (LAN included), unless
explicitly restricted. Observed: an inbound Windows network-access rule `Python` (`Allow`,
profiles `Private, Public`) already existed on the machine and did not require a new
interactive authorisation during this spike — **on a fresh machine, a first launch may
trigger a Windows network-access prompt** ("Allow the application to communicate…") to be accepted
manually (no admin elevation required for the standard prompt, but user interaction is
needed). **Recommendation**: restrict the network-access rule to the WSL subnet
(range observed here, to be re-checked since WSL reassigns it) rather
than leaving the rule open to `Private, Public` with no source filter — or switch to the `mirrored`
mode (above), which would allow a strict loopback bind.

## 5. Linux portability (analysis)

The code exercised in this spike (`openvino.Core()`, `core.available_devices`,
`core.compile_model(model, "NPU")`, `infer_request.infer(...)`) is OpenVINO's **standard** Python
API, identical on Windows and Linux — **no Windows-only call** in the probe script.
OpenVINO's NPU plugin on Linux relies on the `intel_vpu` kernel driver (upstream since recent
kernels; `intel-driver-compiler-npu` package on the Linux side) and exposes the same device name
`"NPU"` in `available_devices` according to Intel's documentation — **not verified empirically here**
(no Linux hardware/kernel with `intel_vpu` available in the WSL environment: the NPU is not
exposed to WSL2 — no `/dev/accel*`). This is an accepted limitation of the
spike, not a point settled by facts: Linux portability rests on Intel's docs + the fact
that the Python API called is generic, but remains to be **confirmed empirically** the day the
backend actually runs on native Linux (outside the scope of this work).

The localhost seam mechanism (§4) is also portable **by construction**: IPC = HTTP over
`pathlib`/config, addressing by IP+port resolved dynamically — nothing specific to
Windows-as-such in the `jbr_inference/serving/` layer. Only the way of *launching* the NPU service
differs by OS (today: `powershell.exe`/`Start-Process` on the Windows side; tomorrow on Linux:
`systemd`/a classic process manager) — these are runbook/tooling details, not business code.

## 6. CPU fallback (documented, not activated)

Had any of the 3 criteria failed, the documented fallback is: same OpenVINO service,
`device="CPU"` in config, HTTP contract unchanged, `jbr_inference/models/registry.toml` unchanged (only the real
endpoint changes device internally). **Not needed here** — all 3 criteria pass — but the
`device` parameter must stay **configurable** (`NPU|CPU`) in the backend implementation in order to
keep this safety net available without a rewrite (graceful degradation if the NPU becomes unavailable
on another machine, or a dev fallback without NPU hardware).

## Recommendations for the backend implementation

- **Device**: `NPU` (`Intel(R) AI Boost`), driver `32.0.100.4239`, OpenVINO `2026.2.1` (Windows
  venv `%USERPROFILE%\jbr-npu-spike\.venv` — throwaway, the backend recreates its own
  `.venv-npu` venv via `uv sync --extra npu` on the repo tooling side; this spike venv is **not**
  the product's).
- **`device` config**: expose `NPU|CPU` as a service parameter (no hard-coded value), to
  keep the CPU fallback available without a contract change.
- **Network seam**: the Windows NPU service binds `0.0.0.0:8090` (port of the
  `jbr_inference/models/registry.toml` placeholder); the WSL client (`jbr_inference/serving/`) resolves the host IP via
  `ip route show default` at start-up (never `localhost`) and composes the URL
  `http://<resolved-ip>:8090`. Provide a Windows network-access rule scoped to the WSL subnet
  (hardening) and document port forwarding as unnecessary (the `0.0.0.0` bind + gateway IP
  is enough, tested in §4).
- **Static shape**: `seq_len=128`, padding/truncation on the client side — carried over unchanged from the
  `spike_probe_static_seqlen128.py` probe script (removed in 0.1.1, readable in the `v0.1.0` tag), which served as a
  minimal template (toy graph, not the real NER model).
