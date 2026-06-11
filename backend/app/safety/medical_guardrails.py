MEDICAL_WARNING = (
    "Cette reponse est une aide informationnelle et ne remplace pas un avis "
    "medical professionnel."
)

GENERAL_CAUTION = (
    "Les informations fournies doivent etre interpretees avec prudence et dans "
    "leur contexte clinique."
)

CONFIDENCE_HIGH = "élevé"
CONFIDENCE_MEDIUM = "moyen"
CONFIDENCE_LOW = "faible"
CONFIDENCE_INSUFFICIENT = "sources insuffisantes"


def confidence_from_scores(scores: list[float]) -> str:
    if not scores:
        return CONFIDENCE_INSUFFICIENT

    best_score = max(scores)
    if best_score >= 0.78 and len(scores) >= 2:
        return CONFIDENCE_HIGH
    if best_score >= 0.55:
        return CONFIDENCE_MEDIUM
    return CONFIDENCE_LOW


def build_cautions(*, safety_cautions: list[str], confidence: str) -> list[str]:
    cautions = [GENERAL_CAUTION, *safety_cautions]
    if confidence in {CONFIDENCE_LOW, CONFIDENCE_INSUFFICIENT}:
        cautions.append(
            "La confiance est limitee; les sources disponibles ne suffisent peut-etre pas a repondre completement."
        )
    return deduplicate(cautions)


def deduplicate(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique
