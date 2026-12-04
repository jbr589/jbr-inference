"""Logique pure de l'inférence NER/anonymisation.

AUCUNE dépendance à `openvino`/`tokenizers`/`numpy` : ce module s'importe et se teste
depuis le venv de BASE (`tests/test_npu_backend.py`), sans installer l'extra `[npu]`. Le
glue OpenVINO/tokenizers (chargement du modèle, tenseurs numpy, HTTP) vit dans
`jbr_inference/backends/npu/server.py`, qui appelle ces fonctions pures pour le pré/post-traitement
—
c'est ce qui rend l'algorithme (padding, regroupement de spans, anonymisation) testable
sans matériel NPU ni même sans l'extra `[npu]` installé.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenPrediction:
    """Un token avec son label NER prédit et son span de caractères d'origine dans le
    texte source (`(0, 0)` pour les tokens spéciaux/de padding, convention `tokenizers`)."""

    label: str
    start: int
    end: int


def pad_or_truncate(ids: list[int], *, seq_len: int, pad_id: int) -> list[int]:
    """Force `ids` à exactement `seq_len` éléments.

    Filet défensif : le NPU ne compile que
    des shapes statiques, jamais une longueur variable. Le tokenizer (`enable_padding`/
    `enable_truncation`, cf. `server.py`) applique déjà ceci en amont ; cette fonction
    reste le dernier rempart, jamais contournée avant l'inférence.
    """
    if len(ids) >= seq_len:
        return ids[:seq_len]
    return ids + [pad_id] * (seq_len - len(ids))


def build_attention_mask(real_length: int, *, seq_len: int) -> list[int]:
    """Masque d'attention pour `real_length` tokens réels sur une shape figée `seq_len`
    (le reste est du padding, masqué à 0)."""
    real = max(0, min(real_length, seq_len))
    return [1] * real + [0] * (seq_len - real)


def extract_entities(
    predictions: list[TokenPrediction], *, text: str, outside_label: str = "O"
) -> list[dict[str, object]]:
    """Regroupe les tokens consécutifs portant le même label NER en entités
    `{text, label, start, end}` (offsets caractères dans `text`).

    Ignore les tokens spéciaux/de padding (span `(0, 0)`) et le label `outside_label`.
    Schéma **IO** du modèle retenu (labels `I-PER`/`I-LOC`/`I-ORG`/`I-MISC`, sans
    distinction `B-`/`I-` de début d'entité) : deux entités adjacentes de MÊME type
    fusionnent en une seule span — limite connue et documentée du modèle
    (`jbr_inference/backends/npu/README.md`), pas un bug de cette fonction.

    Le premier sous-mot d'une entité porte, chez ce tokenizer SentencePiece (marqueur
    `▁`), un offset qui inclut l'espace précédent (ex. `(12, 24)` pour `" Jean Dupont"`) —
    `_span` recadre le span sur `text.strip()` pour ne jamais renvoyer d'espace en tête
    (l'anonymisation, cf. `anonymize_text`, reste ainsi cohérente avec la ponctuation
    d'origine).
    """
    entities: list[dict[str, object]] = []
    label: str | None = None
    start: int | None = None
    end: int | None = None

    def _span(label: str, start: int, end: int) -> dict[str, object]:
        stripped = text[start:end].strip()
        start += text[start:end].find(stripped) if stripped else 0
        end = start + len(stripped)
        return {"text": stripped, "label": label, "start": start, "end": end}

    for pred in predictions:
        is_special = pred.start == 0 and pred.end == 0
        boundary = is_special or pred.label == outside_label
        if boundary or pred.label != label:
            if label is not None and start is not None and end is not None:
                entities.append(_span(label, start, end))
            label, start, end = (
                (None, None, None) if boundary else (pred.label, pred.start, pred.end)
            )
        else:
            end = pred.end

    if label is not None and start is not None and end is not None:
        entities.append(_span(label, start, end))

    return entities


def anonymize_text(text: str, entities: list[dict[str, object]]) -> str:
    """Remplace chaque span d'entité par `[LABEL]`.

    Applique les remplacements de la fin vers le début du texte pour que les offsets des
    spans non encore traités restent valides pendant la construction.
    """
    result = text
    for entity in sorted(entities, key=lambda e: int(e["start"]), reverse=True):
        start = int(entity["start"])
        end = int(entity["end"])
        result = f"{result[:start]}[{entity['label']}]{result[end:]}"
    return result
