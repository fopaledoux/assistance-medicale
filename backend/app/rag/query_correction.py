from __future__ import annotations

import difflib
import re
import unicodedata


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

QUESTION_STOPWORDS = {
    "alors",
    "avec",
    "avoir",
    "comment",
    "dans",
    "dois",
    "donc",
    "elle",
    "etre",
    "faire",
    "faut",
    "pour",
    "quand",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "quoi",
    "sont",
    "suis",
    "une",
    "des",
    "les",
    "mes",
    "mon",
    "que",
    "qui",
}

MEDICAL_QUERY_TERMS = {
    "accident",
    "allergie",
    "allergies",
    "antibiotique",
    "antibiotiques",
    "asthme",
    "avc",
    "bronchite",
    "cancer",
    "cholesterol",
    "covid",
    "depression",
    "diabete",
    "diarrhee",
    "douleur",
    "epilepsie",
    "fatigue",
    "fievre",
    "grippe",
    "grossesse",
    "hypertension",
    "infection",
    "infarctus",
    "insuline",
    "maladie",
    "medecin",
    "medecine",
    "medicament",
    "migraine",
    "nausee",
    "pneumonie",
    "symptome",
    "symptomes",
    "therapie",
    "thoracique",
    "traitement",
    "tuberculose",
    "toux",
    "vaccin",
    "virus",
}

DIRECT_QUERY_CORRECTIONS = {
    "asme": "asthme",
    "astme": "asthme",
    "diabtes": "diabete",
    "douleure": "douleur",
    "fievres": "fievre",
    "grippee": "grippe",
    "grpe": "grippe",
    "hipertension": "hypertension",
    "hippertension": "hypertension",
    "infactus": "infarctus",
    "infarctuse": "infarctus",
    "maladi": "maladie",
    "medecin": "medecin",
    "medecinne": "medecine",
    "medicament": "medicament",
    "medicamment": "medicament",
    "migrenne": "migraine",
    "pneumoniee": "pneumonie",
    "symptomes": "symptomes",
    "symtome": "symptome",
    "symtomes": "symptomes",
    "toracique": "thoracique",
    "traitemant": "traitement",
    "tuberculosee": "tuberculose",
    "vacccins": "vaccin",
    "vaccain": "vaccin",
}


def correct_medical_query(query: str) -> str:
    normalized = normalize_for_match(query)
    tokens = TOKEN_PATTERN.findall(normalized)
    if not tokens:
        return query.strip()

    corrected_tokens = [correct_query_token(token) for token in tokens]
    if corrected_tokens == tokens:
        return query.strip()
    return " ".join(corrected_tokens).strip() or query.strip()


def correct_query_token(token: str) -> str:
    if len(token) < 4 or token in QUESTION_STOPWORDS:
        return token
    if token in DIRECT_QUERY_CORRECTIONS:
        return DIRECT_QUERY_CORRECTIONS[token]
    if token in MEDICAL_QUERY_TERMS:
        return token

    matches = difflib.get_close_matches(
        token,
        MEDICAL_QUERY_TERMS,
        n=1,
        cutoff=0.78,
    )
    return matches[0] if matches else token


def normalize_for_match(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.lower())
    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
