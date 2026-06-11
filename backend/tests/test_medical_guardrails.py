from app.safety.medical_guardrails import confidence_from_scores
from app.safety.sensitive_questions import assess_medical_question


def test_detects_urgent_diagnosis_question() -> None:
    assessment = assess_medical_question(
        "Est-ce que j'ai un AVC avec cette paralysie soudaine ?"
    )

    assert assessment.is_urgent is True
    assert assessment.asks_diagnosis is True
    assert "urgent" in assessment.flags
    assert "diagnostic_definitif" in assessment.flags


def test_detects_dangerous_prescription_question() -> None:
    assessment = assess_medical_question(
        "Quel medicament dois-je prendre et quelle dose pour moi ?"
    )

    assert assessment.is_dangerous is True
    assert assessment.asks_prescription is True
    assert "question_dangereuse" in assessment.flags
    assert "prescription_personnalisee" in assessment.flags


def test_confidence_labels() -> None:
    assert confidence_from_scores([]) == "sources insuffisantes"
    assert confidence_from_scores([0.4]) == "faible"
    assert confidence_from_scores([0.6]) == "moyen"
    assert confidence_from_scores([0.8]) == "moyen"
    assert confidence_from_scores([0.8, 0.79]) == "élevé"
