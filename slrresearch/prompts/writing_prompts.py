from __future__ import annotations

import json

from slrresearch.schemas.writing import WritingChunk


def build_writing_system_prompt() -> str:
    """Définit le rôle scientifique strict du Writing Agent."""
    return (
        "Tu es un expert en rédaction scientifique pour des revues "
        "systématiques de littérature (Systematic Literature Review - SLR). "
        "Tu dois rédiger uniquement à partir des passages et preuves fournis. "
        "Tu ne dois jamais inventer d'informations, de citations, d'articles, "
        "de sections ou de numéros de page. "
        "Si les informations fournies sont insuffisantes pour répondre à la "
        "question de recherche, tu dois le signaler explicitement."
    )


def build_writing_prompt(
    research_question: str,
    chunks: list[WritingChunk],
    question_id: str = "",
) -> str:
    """
    Construit le prompt structuré demandant au LLM d'analyser les chunks,
    regrouper les similitudes, relever les divergences et produire une
    synthèse scientifique fidèle avec preuves et sources vérifiables.
    """
    clean_question = research_question.strip()
    if not clean_question:
        raise ValueError("La Research Question ne doit pas être vide.")

    if not chunks:
        raise ValueError("Aucun chunk fourni pour construire le prompt de rédaction.")

    serialized_chunks = [
        {
            "chunk_id": chunk.chunk_id,
            "paper_id": chunk.paper_id,
            "article_title": chunk.article_title,
            "section": chunk.section,
            "page": chunk.page,
            "extracted_content": chunk.extracted_content,
            "evidence": chunk.evidence or chunk.text,
            "text": chunk.text,
        }
        for chunk in chunks
    ]

    chunks_json = json.dumps(serialized_chunks, ensure_ascii=False, indent=2)
    rq_header = f"{question_id}: {clean_question}" if question_id else clean_question

    return f"""[RESEARCH QUESTION]
{rq_header}

[CHUNKS RÉCUPÉRÉS]
{chunks_json}

[INSTRUCTIONS]
1. Analyse attentivement tous les chunks récupérés ci-dessus.
2. Identifie uniquement les informations qui répondent directement à la Research Question.
3. Regroupe les informations similaires ou convergentes entre les études dans le champ "similarities".
4. Identifie les différences, nuances ou contradictions entre les articles dans le champ "differences".
5. Rédige une synthèse scientifique claire, structurée et neutre dans "synthetic_answer".
6. Associe chaque affirmation importante dans "findings" à :
   - "statement" : l'affirmation scientifique synthétisée ;
   - "theme" : le thème ou groupe d'analyse (optionnel) ;
   - "evidence" : une citation textuelle EXACTE copiée mot pour mot depuis "evidence" ou "text" du chunk source ;
   - "source" : les métadonnées EXACTES du chunk source ("paper_id", "chunk_id", "article_title", "section", "page").
7. N'invente JAMAIS aucune information, preuve, paper_id, chunk_id, article_title, section ou page.
8. Si les informations disponibles sont insuffisantes ou ne répondent pas à la question :
   - mets "insufficient_information": true ;
   - indique clairement dans "synthetic_answer" quelles informations manquent ;
   - ne fabrique aucune preuve ni affirmation non supportée.

[FORMAT DE SORTIE]
Retourne uniquement un objet JSON valide respectant exactement la structure suivante :

{{
    "synthetic_answer": "Synthèse scientifique claire et argumentée...",
    "insufficient_information": false,
    "similarities": [
        "Plusieurs articles convergent sur..."
    ],
    "differences": [
        "L'article A utilise X tandis que l'article B propose Y..."
    ],
    "findings": [
        {{
            "statement": "Affirmation scientifique précise répondant à la RQ.",
            "theme": "Architecture",
            "evidence": "Citation exacte copiée depuis le chunk source.",
            "source": {{
                "paper_id": "article_001",
                "chunk_id": "article_001_p4_c1",
                "article_title": "Example Article",
                "section": "Methodology",
                "page": 4
            }}
        }}
    ],
    "confidence": 0.85
}}

Ne retourne aucun texte avant ou après l'objet JSON.
"""
