"""Harnais commun de bench (latence/débit/qualité).

Tape l'**API commune** (`jbr_inference/serving/app.py`), jamais les services backend
directement — c'est la preuve que le routage `registre -> routeur ->
adaptateur` fonctionne pour les deux backends dans le même process serving
(cf. `jbr_inference/bench/README.md` pour la procédure de lancement complète).

Méthodologie **commune** par sa forme (latence p50/p95, débit, vérification
de qualité, capture des sorties brutes), **pas** par un workload identique :
le GPU sert un LLM génératif (`chat`), le NPU sert un encodeur NER
(`anonymize`) — les débits ne sont pas comparables terme à terme (tokens/s
vs requêtes/s). Honnêteté explicite documentée dans le rapport rendu par
`render_markdown`, pas seulement dans ce docstring.

Toutes les fonctions de mesure/agrégation (`percentiles`, `approx_token_count`,
`summarize`, `render_markdown`) sont **pures** — testables hors-ligne contre
le backend fake (`tests/test_bench_runner.py`, `not gpu and not npu`). Seul
`main()` (CLI) fait de l'I/O réseau réelle et écrit sur disque.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

# --- Le sous-ensemble de httpx.Client/TestClient utilisé ici -----------------------


class HttpClient(Protocol):
    """Sous-ensemble d'API partagé par `httpx.Client` (cible réelle, CLI) et
    `fastapi.testclient.TestClient` (app ASGI en mémoire, tests hors-ligne) — le
    harnais ne dépend jamais d'un des deux concrètement, seulement de `.post`."""

    def post(self, url: str, **kwargs: Any) -> Any: ...


# --- Données de bench FICTIVES (jamais de donnée réelle) ---------------------------


@dataclass(frozen=True)
class ChatSample:
    """Un prompt fictif à réponse connue — vérification de qualité LLM."""

    prompt: str
    #: au moins une de ces sous-chaînes doit apparaître (insensible à la casse)
    #: dans la réponse pour que l'échantillon soit considéré "qualité: PASS".
    expected_substrings: tuple[str, ...]


@dataclass(frozen=True)
class AnonymizeSample:
    """Un texte fictif à entités connues — vérification de qualité encodeur.

    Le vocabulaire de labels diffère entre le backend réel (schéma IO
    `I-PER`/`I-LOC`/`I-ORG`/`I-MISC`) et le fake heuristique (`FAKE_PII`) —
    la vérification porte donc sur le **texte** des entités détectées
    (`entities[].text`), jamais sur un label précis.
    """

    text: str
    expected_entity_substrings: tuple[str, ...]


#: Prompts fictifs à réponse connue publique et générique — jamais une donnée
#: réelle. Structure volontairement
#: courte ("réponds uniquement par...") pour limiter la divagation du LLM et
#: rendre la vérification de qualité fiable.
DEFAULT_CHAT_SAMPLES: tuple[ChatSample, ...] = (
    ChatSample(
        prompt="Quelle est la capitale de l'Italie ? Réponds uniquement par le nom de la ville.",
        expected_substrings=("rome",),
    ),
    ChatSample(
        prompt="Combien font neuf plus trois ? Réponds uniquement par le chiffre.",
        expected_substrings=("12",),
    ),
    ChatSample(
        prompt="Quel est l'oppose du mot chaud ? Réponds en un seul mot.",
        expected_substrings=("froid",),
    ),
)

#: Textes fictifs (noms/entreprises/villes inventés) à entités connues — structure
#: proche de `docs/bench/proofs/npu-2026-07-21.md` (déjà vérifiée détectée correctement
#: par le vrai modèle), personnes/lieux/organisations différents pour rester des
#: données fraîches, jamais une donnée réelle.
DEFAULT_ANONYMIZE_SAMPLES: tuple[AnonymizeSample, ...] = (
    AnonymizeSample(
        text="Le service client de Claire Petit chez Dupont Informatique se trouve a Nantes.",
        expected_entity_substrings=("Claire Petit", "Nantes"),
    ),
    AnonymizeSample(
        text="Bonjour, je m'appelle Marc Lefevre, j'habite a Toulouse et je travaille "
        "chez Solutions Ouest depuis 2019.",
        expected_entity_substrings=("Marc Lefevre", "Toulouse"),
    ),
    AnonymizeSample(
        text="Contactez Julie Moreau a Strasbourg pour plus d'informations.",
        expected_entity_substrings=("Julie Moreau", "Strasbourg"),
    ),
)


# --- Capture + résultat -------------------------------------------------------------


@dataclass
class RequestCapture:
    """Sortie brute d'UNE requête — la preuve, jamais un résumé a posteriori."""

    request: dict[str, Any]
    response: dict[str, Any] | None
    latency_s: float
    ok: bool
    #: `None` = pas de vérification de qualité applicable (requête en échec).
    quality_passed: bool | None
    error: str | None = None


@dataclass
class BenchResult:
    """Toutes les captures d'une cible/tâche, + métriques dérivées (jamais
    stockées en double — calculées à la demande depuis `captures`)."""

    target: str  # "gpu" | "npu" | "fake"
    model_id: str
    task: str  # "chat" | "anonymize"
    #: "ok" tant qu'aucune requête n'a répondu 503 backend_unavailable ;
    #: "unavailable" dès la première dégradation détectée (jamais un crash).
    status: str
    captures: list[RequestCapture] = field(default_factory=list)

    @property
    def latencies_s(self) -> list[float]:
        return [c.latency_s for c in self.captures if c.ok]

    @property
    def n_requests(self) -> int:
        return len(self.captures)

    @property
    def n_errors(self) -> int:
        return sum(1 for c in self.captures if not c.ok)

    @property
    def quality_passed(self) -> int:
        return sum(1 for c in self.captures if c.quality_passed)

    @property
    def quality_total(self) -> int:
        return sum(1 for c in self.captures if c.quality_passed is not None)


# --- Mesures pures (percentiles, débit) ---------------------------------------------


def percentiles(latencies_s: list[float]) -> tuple[float, float]:
    """p50/p95 par tri + "nearest-rank" (pas d'interpolation) — pur, déterministe,
    testable hors-ligne. `(0.0, 0.0)` si vide : dégradation propre, jamais une
    exception (ex. cible entièrement indisponible, zéro requête réussie)."""
    if not latencies_s:
        return (0.0, 0.0)
    ordered = sorted(latencies_s)
    return (_percentile(ordered, 0.50), _percentile(ordered, 0.95))


def _percentile(ordered: list[float], p: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    k = max(0, min(len(ordered) - 1, round(p * (len(ordered) - 1))))
    return ordered[k]


#: Heuristique documentée (PAS un vrai tokenizer) : ~4 caractères/token, ordre de
#: grandeur communément admis pour du texte latin. Utilisée UNIQUEMENT parce que
#: `/v1/chat/completions` de l'API COMMUNE renvoie `usage` à zéro aujourd'hui
#: (`jbr_inference/serving/router.py`, champ non branché sur les backends réels — commentaire
#: "comptage de tokens réel hors périmètre du fake/contrat") : le harnais tape l'API commune,
#: pas le serveur llama.cpp directement, donc n'a pas accès au VRAI compte de
#: tokens du tokenizer GPU. La seule mesure tokens/s EXACTE (vrai tokenizer)
#: reste celle déjà capturée en direct contre llama.cpp-server
#: (`docs/bench/proofs/gpu-2026-07-21.md`, ~30 tok/s réels, port 8081) — le débit
#: calculé ici est un PROXY, explicitement étiqueté "approx" partout où il
#: apparaît (rapport JSON/Markdown compris).
_APPROX_CHARS_PER_TOKEN = 4


def approx_token_count(text: str) -> int:
    """Estimation grossière (~4 caractères/token) du nombre de tokens d'une
    réponse — jamais un vrai compte de tokenizer. Cf. docstring `_APPROX_CHARS_PER_TOKEN`."""
    return max(1, round(len(text) / _APPROX_CHARS_PER_TOKEN))


# --- Exécution des bench (I/O réseau via HttpClient injecté) ------------------------


def run_chat_bench(
    client: HttpClient,
    *,
    target: str,
    model_id: str,
    samples: tuple[ChatSample, ...] = DEFAULT_CHAT_SAMPLES,
) -> BenchResult:
    """Exerce `POST /v1/chat/completions` de l'API commune, une requête par
    échantillon. Dégrade proprement (`status="unavailable"`) sur 503
    `backend_unavailable` — jamais une exception qui interrompt le harnais.

    Le timeout se configure une seule fois, à la construction du `client`
    (même patron que
    `jbr_inference/backends/gpu/adapter.py`/`jbr_inference/backends/npu/adapter.py`) —
    jamais rejoué par requête ici.
    """
    result = BenchResult(target=target, model_id=model_id, task="chat", status="ok")
    for sample in samples:
        request_body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": sample.prompt}],
        }
        capture = _post(client, "/v1/chat/completions", request_body)
        if capture.error == "backend_unavailable":
            result.status = "unavailable"
        elif capture.ok and capture.response is not None:
            content = capture.response["choices"][0]["message"]["content"]
            passed = any(s.lower() in content.lower() for s in sample.expected_substrings)
            capture = RequestCapture(
                capture.request, capture.response, capture.latency_s, True, passed
            )
        result.captures.append(capture)
    return result


def run_anonymize_bench(
    client: HttpClient,
    *,
    target: str,
    model_id: str,
    samples: tuple[AnonymizeSample, ...] = DEFAULT_ANONYMIZE_SAMPLES,
) -> BenchResult:
    """Exerce `POST /v1/anonymize` de l'API commune, une requête par échantillon.
    Même contrat de dégradation que `run_chat_bench` (timeout configuré une
    seule fois à la construction du `client`)."""
    result = BenchResult(target=target, model_id=model_id, task="anonymize", status="ok")
    for sample in samples:
        request_body: dict[str, Any] = {"model": model_id, "text": sample.text}
        capture = _post(client, "/v1/anonymize", request_body)
        if capture.error == "backend_unavailable":
            result.status = "unavailable"
        elif capture.ok and capture.response is not None:
            detected = {e["text"].lower() for e in capture.response["entities"]}
            passed = all(
                any(expected.lower() in text for text in detected)
                for expected in sample.expected_entity_substrings
            )
            capture = RequestCapture(
                capture.request, capture.response, capture.latency_s, True, passed
            )
        result.captures.append(capture)
    return result


def _post(client: HttpClient, path: str, request_body: dict[str, Any]) -> RequestCapture:
    """POST chronométré + capture brute — jamais ne lève : toute panne réseau
    (ex. `httpx.ConnectError` d'une cible non lancée) est capturée comme une
    requête en échec, pas une exception qui interrompt le harnais."""
    started = time.perf_counter()
    try:
        resp = client.post(path, json=request_body)
    except Exception as exc:  # noqa: BLE001 - dégradation volontairement large (réseau bas niveau)
        latency_s = time.perf_counter() - started
        return RequestCapture(
            request_body, None, latency_s, ok=False, quality_passed=None, error=str(exc)
        )
    latency_s = time.perf_counter() - started
    if resp.status_code == 503:
        return RequestCapture(
            request_body,
            resp.json(),
            latency_s,
            ok=False,
            quality_passed=None,
            error="backend_unavailable",
        )
    if resp.status_code != 200:
        return RequestCapture(
            request_body,
            _safe_json(resp),
            latency_s,
            ok=False,
            quality_passed=None,
            error=f"http_{resp.status_code}",
        )
    return RequestCapture(request_body, resp.json(), latency_s, ok=True, quality_passed=None)


def _safe_json(resp: Any) -> dict[str, Any] | None:
    try:
        return resp.json()
    except Exception:  # noqa: BLE001 - capture best-effort, jamais bloquant
        return None


# --- Configuration + orchestration ---------------------------------------------------


@dataclass(frozen=True)
class BenchConfig:
    """Configuration résolue d'une campagne de bench — jamais de valeur en dur
    ailleurs que les défauts documentés ici (alignés `jbr_inference/models/registry.toml`)."""

    base_url: str = "http://127.0.0.1:8000"
    targets: tuple[str, ...] = ("gpu", "npu")
    gpu_model_id: str = "qwen2.5-7b-instruct-q4km"
    npu_model_id: str = "ner-anonymizer-fr-int8"
    fake_chat_model_id: str = "fake-chat-7b"
    fake_anonymize_model_id: str = "fake-anonymizer"
    timeout_s: float = 30.0
    out_dir: Path = Path("docs/bench/results")
    date: str | None = None


def run_bench(client: HttpClient, config: BenchConfig) -> list[BenchResult]:
    """Orchestre les cibles demandées. Chaque cible est **indépendante** :
    une cible absente de `config.targets`, ou indisponible au runtime, ne
    fait jamais échouer les autres."""
    results: list[BenchResult] = []
    if "gpu" in config.targets:
        results.append(run_chat_bench(client, target="gpu", model_id=config.gpu_model_id))
    if "npu" in config.targets:
        results.append(run_anonymize_bench(client, target="npu", model_id=config.npu_model_id))
    if "fake" in config.targets:
        results.append(run_chat_bench(client, target="fake", model_id=config.fake_chat_model_id))
        results.append(
            run_anonymize_bench(client, target="fake", model_id=config.fake_anonymize_model_id)
        )
    return results


# --- Agrégation + rapport --------------------------------------------------------------


def summarize(result: BenchResult) -> dict[str, Any]:
    """Métriques dérivées d'un `BenchResult`, format prêt pour JSON/Markdown."""
    p50, p95 = percentiles(result.latencies_s)
    total_latency_s = sum(result.latencies_s)
    summary: dict[str, Any] = {
        "target": result.target,
        "model_id": result.model_id,
        "task": result.task,
        "status": result.status,
        "n_requests": result.n_requests,
        "n_errors": result.n_errors,
        "latency_p50_s": round(p50, 4),
        "latency_p95_s": round(p95, 4),
        "quality_passed": result.quality_passed,
        "quality_total": result.quality_total,
    }
    if result.task == "chat":
        total_tokens = sum(
            approx_token_count(c.response["choices"][0]["message"]["content"])
            for c in result.captures
            if c.ok and c.response is not None
        )
        summary["throughput_tokens_per_s_approx"] = (
            round(total_tokens / total_latency_s, 2) if total_latency_s > 0 else 0.0
        )
    else:
        summary["throughput_requests_per_s"] = (
            round(result.n_requests / total_latency_s, 2) if total_latency_s > 0 else 0.0
        )
    return summary


_METHODOLOGY_NOTE = """## Méthodologie

Le harnais tape l'**API commune** OpenAI-compatible (`jbr_inference/serving/app.py`), jamais les
services backend directement — preuve que le routage
`registre -> routeur -> adaptateur` fonctionne pour les deux backends dans le
même process serving. Une requête HTTP par échantillon fictif, latence
chronométrée en wall-clock côté client.

**Honnêteté méthodologique (volontaire, pas un oubli)** : GPU et NPU exercent des
**tâches différentes** (LLM génératif `chat` vs encodeur `anonymize`) — le harnais
est commun par sa **forme** (latence p50/p95, débit, vérification de qualité,
capture brute), pas par un **workload identique**. Les débits ne sont donc **pas**
comparables terme à terme : tokens/s (GPU) et requêtes/s (NPU) mesurent des choses
différentes. Une comparaison **même-modèle cross-device** est explicitement notée
**V-next**.

Le débit GPU (`throughput_tokens_per_s_approx`) est une **estimation** (~4
caractères/token, PAS un vrai tokenizer) : l'API commune renvoie `usage` à zéro
aujourd'hui (`jbr_inference/serving/router.py`, champ non branché sur les backends
réels). La seule mesure tokens/s **exacte** (vrai tokenizer
llama.cpp) reste celle capturée en direct contre le serveur GPU
(`docs/bench/proofs/gpu-2026-07-21.md`, ~30 tok/s réels) — ce rapport la référence,
il ne la remplace pas.

Vérification de **qualité** : LLM = réponse à un prompt à réponse connue (ex.
capitale d'un pays) ; encodeur = les entités fictives attendues (nom/ville
inventés) sont bien détectées, indépendamment du label exact (le vocabulaire de
labels diffère entre le schéma IO du modèle réel et l'heuristique du backend
fake).

Données de bench **entièrement fictives** (prompts + textes NER inventés) —
jamais une donnée réelle.
"""


def render_markdown(results: list[BenchResult], *, generated_at: str) -> str:
    """Rapport Markdown committable : méthodologie + tableau comparatif +
    sorties brutes capturées (la preuve, jamais un résumé seul)."""
    lines: list[str] = [f"# Bench NPU vs GPU — {generated_at}", "", _METHODOLOGY_NOTE, ""]
    lines.append("## Résultats comparatifs")
    lines.append("")
    lines.append(
        "| Cible | Tâche | Modèle | Statut | Requêtes | Erreurs | p50 (s) | p95 (s) "
        "| Débit | Qualité |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for result in results:
        summary = summarize(result)
        throughput = summary.get("throughput_tokens_per_s_approx")
        throughput_label = (
            f"{throughput} tok/s (approx)"
            if throughput is not None
            else f"{summary['throughput_requests_per_s']} req/s"
        )
        lines.append(
            f"| {summary['target']} | {summary['task']} | {summary['model_id']} | "
            f"{summary['status']} | {summary['n_requests']} | {summary['n_errors']} | "
            f"{summary['latency_p50_s']} | {summary['latency_p95_s']} | {throughput_label} | "
            f"{summary['quality_passed']}/{summary['quality_total']} |"
        )
    lines.append("")
    lines.append("## Sorties brutes capturées")
    for result in results:
        lines.append("")
        lines.append(f"### {result.target} — {result.task} — {result.model_id}")
        for i, capture in enumerate(result.captures, start=1):
            lines.append("")
            lines.append(
                f"#### Requête {i} (latence {capture.latency_s:.4f}s, "
                f"qualité: {_quality_label(capture.quality_passed)})"
            )
            lines.append("")
            lines.append("Requête :")
            lines.append("```json")
            lines.append(json.dumps(capture.request, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
            lines.append("Réponse :")
            lines.append("```json")
            lines.append(json.dumps(capture.response, ensure_ascii=False, indent=2))
            lines.append("```")
            if capture.error:
                lines.append("")
                lines.append(f"Erreur : `{capture.error}`")
    lines.append("")
    return "\n".join(lines)


def _quality_label(passed: bool | None) -> str:
    if passed is None:
        return "n/a"
    return "PASS" if passed else "FAIL"


def write_report(
    results: list[BenchResult], *, out_dir: Path, date: str | None = None
) -> tuple[Path, Path]:
    """Écrit `<out_dir>/<date>.json` + `.md` (créés si besoin) — un
    rapport committable."""
    resolved_date = date or datetime.now(UTC).strftime("%Y-%m-%d")
    generated_at = datetime.now(UTC).isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{resolved_date}.json"
    md_path = out_dir / f"{resolved_date}.md"

    payload = {
        "generated_at_utc": generated_at,
        "results": [{**summarize(r), "captures": [asdict(c) for c in r.captures]} for r in results],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    md_path.write_text(render_markdown(results, generated_at=generated_at))
    return json_path, md_path


# --- CLI ------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Harnais bench commun latence/débit/qualité — GPU vs NPU via l'API commune.")
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help=(
            "URL de l'API commune (jbr_inference.serving.app:app) déjà lancée — "
            "pas les services backend directement."
        ),
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["gpu", "npu"],
        choices=["gpu", "npu", "fake"],
        help="Cibles à exercer, chacune indépendante (une cible indisponible dégrade proprement).",
    )
    parser.add_argument("--gpu-model", default="qwen2.5-7b-instruct-q4km")
    parser.add_argument("--npu-model", default="ner-anonymizer-fr-int8")
    parser.add_argument("--out-dir", default="docs/bench/results")
    parser.add_argument("--date", default=None, help="Défaut : date UTC du jour (YYYY-MM-DD).")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = BenchConfig(
        base_url=args.base_url,
        targets=tuple(args.targets),
        gpu_model_id=args.gpu_model,
        npu_model_id=args.npu_model,
        timeout_s=args.timeout_s,
        out_dir=Path(args.out_dir),
        date=args.date,
    )

    client = httpx.Client(base_url=config.base_url, timeout=config.timeout_s)
    try:
        results = run_bench(client, config)
    finally:
        client.close()

    for result in results:
        summary = summarize(result)
        throughput = summary.get(
            "throughput_tokens_per_s_approx", summary.get("throughput_requests_per_s")
        )
        print(
            f"[{summary['target']}/{summary['task']}] status={summary['status']} "
            f"n={summary['n_requests']} erreurs={summary['n_errors']} "
            f"p50={summary['latency_p50_s']}s p95={summary['latency_p95_s']}s "
            f"débit={throughput} qualité={summary['quality_passed']}/{summary['quality_total']}"
        )

    json_path, md_path = write_report(results, out_dir=config.out_dir, date=config.date)
    print(f"Rapport écrit : {json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
