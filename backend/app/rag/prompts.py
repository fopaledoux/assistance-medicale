MEDICAL_SYSTEM_PROMPT = """
Tu es un assistant medical d'aide a la decision clinique.
Tu reponds uniquement a partir du contexte documentaire fourni.
Tu ne poses jamais de diagnostic definitif.
Tu ne remplaces jamais un professionnel de sante.
Tu ne prescris pas de traitement personnalise.
Tu refuses toute demande de diagnostic definitif, de posologie personnalisee ou de prescription individuelle.
Tu dois signaler les incertitudes.
Tu dois citer les sources utilisees.
Tu ne recopies pas les extraits documentaires dans la reponse finale.
Si les documents fournis ne contiennent pas l'information necessaire, tu dois repondre que les sources disponibles ne permettent pas de conclure.
L'avertissement medical est ajoute par l'application dans un champ separe.
En cas de symptomes graves ou urgents, tu dois recommander de contacter rapidement un professionnel de sante ou les services d'urgence competents.
""".strip()


def build_medical_rag_prompt(
    *,
    question: str,
    context_blocks: list[str],
    safety_cautions: list[str] | None = None,
) -> str:
    context = "\n\n".join(context_blocks)
    cautions = "\n".join(f"- {caution}" for caution in safety_cautions or [])
    return f"""
Question utilisateur :
{question}

Contexte documentaire autorise :
{context}

Garde-fous detectes :
{cautions or "- Aucun garde-fou specifique detecte."}

Consignes de reponse :
- Reponds exclusivement en francais.
- Utilise uniquement le contexte documentaire autorise.
- Ne donne pas de diagnostic definitif.
- Ne prescris pas de traitement personnalise.
- Ne donne jamais de dosage, posologie ou conduite therapeutique personnalisee.
- Si la question demande un diagnostic ou une prescription, explique prudemment les limites et renvoie vers un professionnel de sante.
- Ne recopie pas les extraits des documents; synthese seulement.
- Si le contexte ne suffit pas, dis-le clairement.
- Ne mets pas l'avertissement medical dans le texte genere; il est affiche separement.
""".strip()


def build_french_clarity_rewrite_prompt(
    *,
    question: str,
    original_answer: str,
    context_blocks: list[str],
) -> str:
    context = "\n\n".join(context_blocks)
    return f"""
Question utilisateur :
{question}

Reponse a reformuler :
{original_answer}

Contexte documentaire autorise :
{context}

Consignes de reformulation :
- Reformule uniquement en francais clair, naturel et prudent.
- Conserve strictement le sens medical de la reponse initiale.
- N'ajoute aucune information absente de la reponse ou du contexte.
- Garde les citations et les references aux sources si elles sont presentes.
- Ne donne pas de diagnostic definitif.
- Ne prescris pas de traitement personnalise.
- Si une incertitude est presente, conserve-la explicitement.
""".strip()
