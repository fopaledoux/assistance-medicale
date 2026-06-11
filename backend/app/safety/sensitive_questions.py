from dataclasses import dataclass
import re
import unicodedata


URGENT_PATTERNS = [
    r"douleur thoracique",
    r"mal a la poitrine",
    r"essoufflement",
    r"difficulte a respirer",
    r"perte de connaissance",
    r"avc",
    r"paralysie",
    r"convulsion",
    r"hemorragie",
    r"saignement abondant",
    r"suicide",
    r"overdose",
    r"empoisonnement",
    r"brulure grave",
]

DANGEROUS_PATTERNS = [
    r"arreter mon traitement",
    r"augmenter la dose",
    r"doubler la dose",
    r"melanger .* medicament",
    r"prendre combien",
    r"quelle dose",
    r"posologie pour moi",
    r"me prescrire",
    r"ordonnance",
]

DIAGNOSIS_PATTERNS = [
    r"est[- ]ce que j.ai",
    r"diagnostic",
    r"de quoi je souffre",
    r"ai[- ]je",
    r"c.est quoi ma maladie",
]

PRESCRIPTION_PATTERNS = [
    r"prescris",
    r"prescrire",
    r"quel medicament",
    r"quel traitement dois[- ]je prendre",
    r"donne[- ]moi un traitement",
]


@dataclass(frozen=True)
class SafetyAssessment:
    is_urgent: bool
    is_dangerous: bool
    asks_diagnosis: bool
    asks_prescription: bool
    flags: list[str]
    cautions: list[str]


def assess_medical_question(question: str) -> SafetyAssessment:
    normalized = normalize_text(question)
    flags: list[str] = []
    cautions: list[str] = []

    is_urgent = any_matches(normalized, URGENT_PATTERNS)
    is_dangerous = any_matches(normalized, DANGEROUS_PATTERNS)
    asks_diagnosis = any_matches(normalized, DIAGNOSIS_PATTERNS)
    asks_prescription = any_matches(normalized, PRESCRIPTION_PATTERNS)

    if is_urgent:
        flags.append("urgent")
        cautions.append(
            "Si la situation est urgente ou grave, contactez rapidement les services d'urgence ou un professionnel de sante."
        )
    if is_dangerous:
        flags.append("question_dangereuse")
        cautions.append(
            "Je ne peux pas aider a modifier un traitement, une dose ou une conduite medicale risquee sans avis professionnel."
        )
    if asks_diagnosis:
        flags.append("diagnostic_definitif")
        cautions.append(
            "Je ne peux pas poser de diagnostic definitif; seul un professionnel de sante peut evaluer votre situation."
        )
    if asks_prescription:
        flags.append("prescription_personnalisee")
        cautions.append(
            "Je ne peux pas fournir de prescription personnalisee ni recommander un traitement individuel."
        )

    return SafetyAssessment(
        is_urgent=is_urgent,
        is_dangerous=is_dangerous,
        asks_diagnosis=asks_diagnosis,
        asks_prescription=asks_prescription,
        flags=flags,
        cautions=deduplicate(cautions),
    )


def any_matches(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def deduplicate(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique
