
import json


def build_evidence_extraction_prompt(
    chunks: list,
    facets: list,
) -> str:
    if not chunks:
        raise ValueError("Aucun chunk à analyser.")

    if not facets:
        raise ValueError("Aucune facette à traiter.")

    chunks_data = [
        {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
        }
        for chunk in chunks
    ]

    facets_data = [
        {
            "id": facet.id,
            "label": facet.label,
            "keywords": facet.keywords,
            "query_hint": facet.query_hint,
        }
        for facet in facets
    ]

    chunks_json = json.dumps(
        chunks_data,
        ensure_ascii=False,
        indent=2,
    )

    facets_json = json.dumps(
        facets_data,
        ensure_ascii=False,
        indent=2,
    )

    return f"""
Tu es un expert en extraction de preuves scientifiques
dans le cadre d'une Systematic Literature Review (SLR).

Ta mission est d'extraire des preuves pertinentes
à partir des passages scientifiques fournis.

FACETTES À ANALYSER
{facets_json}

CHUNKS RÉCUPÉRÉS
{chunks_json}

INSTRUCTIONS

1. Analyse les chunks en fonction des facettes demandées.

2. Identifie les informations qui répondent directement
   aux facettes de recherche.

3. Pour chaque preuve pertinente, fournis :
   - chunk_id : identifiant du chunk source.
   - answer : réponse synthétique et fidèle au passage.
   - supporting_quote : citation exacte extraite du passage.

4. Chaque preuve doit être directement soutenue
   par son supporting_quote.

5. Ne produis pas de preuve si le passage ne contient
   pas d'information pertinente.

6. Ne complète pas les informations manquantes
   avec tes connaissances générales.

7. Ne reformule jamais supporting_quote :
   elle doit être copiée exactement depuis le chunk source.

8. N'invente aucun chunk_id.

9. Plusieurs preuves peuvent être extraites d'un même chunk.

10. Si aucune preuve pertinente n'est trouvée,
    retourne une liste vide.

FORMAT DE SORTIE

Retourne uniquement un objet JSON valide :

{{
    "evidences": [
        {{
            "chunk_id": "chunk_001",
            "answer": "The study demonstrates that ...",
            "supporting_quote": "Exact quotation copied from the chunk."
        }}
    ]
}}

Ne retourne aucune explication avant ou après le JSON.
"""
