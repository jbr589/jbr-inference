# Spike — Environnement NPU : driver / OpenVINO / couture localhost WSL↔Windows

Date : 2026-07-21. Spike borné (étude de faisabilité, pas de code de production).

## Verdict

**GO NPU.** Les 3 critères du spike sont vérifiés par des faits capturés ci-dessous :

1. `"NPU"` énuméré par OpenVINO côté Windows natif — **OK**.
2. Inférence réelle, shape statique `seq_len=128`, exécutée sur le device `NPU` (pas un repli CPU
   silencieux) — **OK**.
3. Service HTTP Windows natif joignable depuis WSL — **OK**, via un mécanisme précis (IP de
   passerelle par défaut + bind `0.0.0.0`, **pas** `localhost`/`127.0.0.1`) documenté en détail
   ci-dessous.

**Device retenu pour le backend : `NPU`** (`Intel(R) AI Boost`). Le repli `CPU` (même contrat,
`device="CPU"` en config) reste documenté en fin de rapport comme filet, non activé.

## 1. Driver NPU (Windows natif)

```
$ powershell.exe -Command "Get-PnpDevice -PresentOnly | Where-Object {$_.FriendlyName -match 'NPU|AI Boost'} | Format-List FriendlyName,Status,DriverVersion,InstanceId"

FriendlyName : Intel(R) AI Boost
Status       : OK
InstanceId   : PCI\VEN_8086&DEV_AD1D&…   (identifiant d’instance omis)
```

Le champ `DriverVersion` de `Get-PnpDevice` n'est pas peuplé pour ce périphérique ; version
obtenue via `Get-PnpDeviceProperty` :

```
$ powershell.exe -Command "Get-PnpDevice -PresentOnly | Where-Object {$_.FriendlyName -match 'AI Boost'} | Get-PnpDeviceProperty -KeyName 'DEVPKEY_Device_DriverVersion','DEVPKEY_Device_DriverDate' | Select-Object KeyName,Data"

DEVPKEY_Device_DriverVersion  32.0.100.4239
DEVPKEY_Device_DriverDate     05/08/2025 02:00:00
```

- **Driver NPU** : `32.0.100.4239` (2025-05-08), statut `OK`.
- **Windows** : build `10.0.26200.8875` (`[System.Environment]::OSVersion.Version` →
  `10.0.26200.0`). `Get-ComputerInfo -Property WindowsProductName` renvoie `"Windows 10 Pro"` —
  incohérence connue du champ registre historique sur les builds Windows 11 récentes (le build
  26200 correspond à une branche Windows 11), sans impact sur le spike.

## 2. OpenVINO côté Windows natif

**Python Windows** : Python 3.13 (lanceur `py -3.13`) déjà présent (`python 3.13.3`), aucune installation
nécessaire (`winget` non sollicité — pas de prérequis d'élévation UAC rencontré). `py -0p` liste
aussi Python 3.14 (non utilisé, wheel OpenVINO ciblée `cp313`).

**Venv utilisateur** (jamais d'install machine/admin), sous `<WIN_HOME>/jbr-npu-spike/.venv`
(`%USERPROFILE%\jbr-npu-spike\.venv` côté Windows ; `<WIN_HOME>` = ce répertoire personnel vu
depuis WSL, trouvé via `cmd.exe /c "echo %USERPROFILE%"`) :

```
$ powershell.exe -Command "py -3.13 -m venv %USERPROFILE%\jbr-npu-spike\.venv"
$ powershell.exe -Command "%USERPROFILE%\jbr-npu-spike\.venv\Scripts\python.exe -m pip install --upgrade pip openvino"
...
Successfully installed numpy-2.4.6 openvino-2026.2.1 openvino-telemetry-2025.2.0 pip-26.1.2
```

- **OpenVINO** : `2026.2.1` (`ov.get_version()` → `2026.2.1-21919-ede283a88e3-releases/2026/2`).
- Wheel `cp313-win_amd64` disponible directement sur PyPI, aucun repli de version Python requis.

**`available_devices`** :

```
$ powershell.exe -Command "...python.exe -c \"import openvino as ov; core = ov.Core(); print(core.available_devices); ...\""

available_devices: ['CPU', 'GPU.0', 'GPU.1', 'NPU']
CPU   -> Intel(R) Core(TM) Ultra 7 265K
GPU.0 -> Intel(R) Graphics (iGPU)
GPU.1 -> NVIDIA GeForce RTX 3060 (dGPU)
NPU   -> Intel(R) AI Boost
```

`"NPU"` est bien énumérée, nom complet cohérent avec le device physique confirmé en §1.

## 3. Inférence NPU réelle, shape statique `seq_len=128`

Script jetable (retiré en 0.1.1, il reste lisible dans le tag `v0.1.0`) : `spike_probe_static_seqlen128.py`. Il construisait un petit graphe
en mémoire (paramètre `f32[1,128]` → `MatMul` poids constants `[128,32]` → `Add` biais → `Softmax`),
compilé **directement** avec `core.compile_model(model, "NPU")` (device explicite, pas `"AUTO"` —
OpenVINO ne peut pas rediriger silencieusement vers CPU sur un nom de device explicite : soit `NPU`
compile et exécute, soit l'appel lève une exception).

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

Compilation et inférence réussies sur le device `NPU`, sortie `softmax` cohérente (somme ≈ 1.0,
tolérance flottante `1e-3` respectée dans le script). Shape d'entrée strictement statique
`[1, 128]` — aucun repli CPU implicite possible vu le device explicite demandé.

## 4. Couture localhost Windows ↔ WSL

**Environnement réseau WSL constaté** :

```
$ cat /etc/wsl.conf
[boot]
systemd=true
[user]
default=<USER>

$ powershell.exe -Command "Test-Path $env:USERPROFILE\.wslconfig"  → False (pas de .wslconfig)
$ powershell.exe -Command "wsl --version"
Version WSL : 2.6.3.0 · noyau 6.6.87.2-1 · Windows 10.0.26200.8875

$ ip route show default
default via 192.0.2.1 dev eth0 proto kernel
```

Pas de `networkingMode=mirrored` configuré (aucun `.wslconfig`) ⇒ **WSL2 tourne en mode NAT
classique**. Confirmation empirique (serveur HTTP Windows natif `python -m http.server`, contenu
marqueur `npu-spike-http-ok`) :

| Cible testée depuis WSL                              | Résultat                          |
|-------------------------------------------------------|------------------------------------|
| `curl http://localhost:18090/probe.txt`               | **échec** — `Couldn't connect` (7) |
| `curl http://127.0.0.1:18090/probe.txt`                | **échec** — `Couldn't connect` (7) |
| `curl http://192.0.2.1:18090/probe.txt` (bind `0.0.0.0` côté Windows) | **OK — HTTP 200**, corps `npu-spike-http-ok` |
| `curl http://192.0.2.1:18091/probe.txt` (bind `127.0.0.1` côté Windows) | **échec** — timeout (28) |

`192.0.2.1` = IP de la passerelle par défaut WSL, extraite dynamiquement de
`ip route show default | awk '{print $3}'` — **ne pas la coder en dur**, elle est réattribuée par
DHCP interne WSL et peut changer entre redémarrages/reboots. Vérification annexe : le nameserver de
`/etc/resolv.conf` (`192.0.2.254`) n'est **pas** égal à l'IP de la passerelle sur cette
installation WSL — ne pas utiliser `resolv.conf` comme raccourci pour trouver l'IP hôte, seule
`ip route show default` est fiable ici.

**Mécanisme retenu** :
- Le service NPU Windows **doit binder `0.0.0.0`** (toutes interfaces), pas `127.0.0.1` — un bind
  loopback strict est **injoignable** depuis WSL en mode NAT (prouvé ci-dessus), quelle que soit
  l'IP utilisée côté WSL.
- Le client WSL (couche `jbr_inference/serving/`) doit résoudre l'IP hôte **dynamiquement** au démarrage via
  `ip route show default` (ou équivalent programmatique — `python -c "import subprocess; ..."` ou
  lecture de `/proc/net/route`), **jamais** `localhost`/`127.0.0.1` ni une IP codée en dur.
- Alternative non retenue ici : activer le **mode réseau `mirrored`** (`.wslconfig` +
  `networkingMode=mirrored`, puis `wsl --shutdown`) unifierait l'espace réseau et permettrait un
  vrai bind loopback `127.0.0.1` joignable depuis WSL — **non testé dans ce spike** : nécessite un
  redémarrage complet de WSL (disruptif pour les sessions WSL ouvertes), et sort du périmètre borné. À
  évaluer en durcissement ultérieur si l'exposition `0.0.0.0` pose souci (cf. note sécu ci-dessous).

**Note sécurité (implication du bind `0.0.0.0`)** : binder sur `0.0.0.0` rend le service joignable
non seulement depuis WSL mais depuis **toute interface réseau de la machine** (LAN inclus), sauf
restriction explicite. Constaté : une règle de pare-feu Windows entrante `Python` (`Allow`,
profils `Private, Public`) préexistait déjà sur la machine et n'a pas nécessité de nouvelle
autorisation interactive pendant ce spike — **sur une machine fraîche, un premier lancement peut
déclencher une invite pare-feu Windows** ("Autoriser l'application à communiquer…") à accepter
manuellement (pas d'élévation admin requise pour l'invite standard, mais interaction utilisateur
nécessaire). **Recommandation** : restreindre la règle de pare-feu au sous-réseau WSL
(plage observée ici, à re-vérifier car réattribuée par WSL) plutôt
que de laisser la règle ouverte à `Private, Public` sans filtre de source — ou basculer sur le mode
`mirrored` (ci-dessus) qui permettrait un bind loopback strict.

## 5. Portabilité Linux (analyse)

Le code exercé dans ce spike (`openvino.Core()`, `core.available_devices`,
`core.compile_model(model, "NPU")`, `infer_request.infer(...)`) est l'API Python **standard**
d'OpenVINO, identique sur Windows et Linux — **aucun appel Windows-only** dans le script de sonde.
Le plugin NPU d'OpenVINO sur Linux s'appuie sur le driver noyau `intel_vpu` (upstream depuis les
noyaux récents ; paquet `intel-driver-compiler-npu` côté Linux) et expose le même nom de device
`"NPU"` dans `available_devices` d'après la documentation Intel — **non vérifié empiriquement ici**
(pas de matériel/noyau Linux avec `intel_vpu` disponible dans l'environnement WSL : le NPU n'est pas
exposé à WSL2 — aucun `/dev/accel*`). C'est une limite assumée du
spike, pas un point tranché par des faits : la portabilité Linux repose sur la doc Intel + le fait
que l'API Python appelée est générique, mais reste à **confirmer empiriquement** le jour où le
backend tourne réellement sur Linux natif (hors périmètre de ce chantier).

Le mécanisme de couture localhost (§4) est lui aussi portable **par construction** : IPC = HTTP sur
`pathlib`/config, adressage par IP+port résolus dynamiquement — rien de spécifique à
Windows-en-tant-que-tel dans la couche `jbr_inference/serving/`. Seule la manière de *lancer* le service NPU
diffère par OS (aujourd'hui : `powershell.exe`/`Start-Process` côté Windows ; demain sur Linux :
`systemd`/process manager classique) — ce sont des détails de runbook/outillage, pas de code métier.

## 6. Repli CPU (documenté, non activé)

Si un des 3 critères avait échoué, le repli documenté est : même service OpenVINO,
`device="CPU"` en config, contrat HTTP inchangé, `jbr_inference/models/registry.toml` inchangé (seul l'endpoint
réel change de device en interne). **Non nécessaire ici** — les 3 critères passent — mais le
paramètre `device` doit rester **configurable** (`NPU|CPU`) dans l'implémentation du backend pour
garder ce filet disponible sans réécriture (dégradation gracieuse si le NPU devient indisponible
sur une autre machine, ou repli de dev sans matériel NPU).

## Recommandations pour l'implémentation du backend

- **Device** : `NPU` (`Intel(R) AI Boost`), driver `32.0.100.4239`, OpenVINO `2026.2.1` (venv
  Windows `%USERPROFILE%\jbr-npu-spike\.venv` — jetable, le backend recrée son propre venv
  `.venv-npu` via `uv sync --extra npu` côté outillage du repo, ce venv de spike n'est **pas**
  celui du produit).
- **Config `device`** : exposer `NPU|CPU` en paramètre du service (pas de valeur codée en dur), pour
  garder le repli CPU disponible sans changement de contrat.
- **Couture réseau** : le service NPU Windows binde `0.0.0.0:8090` (port du placeholder
  `jbr_inference/models/registry.toml`) ; le client WSL (`jbr_inference/serving/`) résout l'IP hôte via
  `ip route show default` au démarrage (jamais `localhost`) et compose l'URL
  `http://<ip-résolue>:8090`. Prévoir une règle de pare-feu Windows scoping le sous-réseau WSL
  (durcissement) et documenter le port-forward comme non nécessaire (le bind `0.0.0.0` + gateway IP
  suffit, testé §4).
- **Shape statique** : `seq_len=128`, pad/troncature côté client — reconduit tel quel du script de
  sonde `spike_probe_static_seqlen128.py` (retiré en 0.1.1, lisible dans le tag `v0.1.0`), qui servait de
  patron minimal (graphe jouet, pas le modèle NER réel).
