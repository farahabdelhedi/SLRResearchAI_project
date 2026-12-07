
import json


def build_technology_extraction_prompt(questions: list) -> str:
    questions_data = [
        {
            "identifier": question.identifier,
            "question": question.question
        }
        for question in questions
    ]

    questions_json = json.dumps(
        questions_data,
        ensure_ascii=False,
        indent=2
    )

    example_questions = [
        {
            "identifier": "RQ1",
            "question": (
                "How do machine learning models predict student "
                "performance in higher education?"
            ),
        },
        {
            "identifier": "RQ2",
            "question": (
                "Which educational data are used to assess these models?"
            ),
        },
    ]
    example_output = {
        "technologies": [
            "Machine Learning",
            "Predictive Modeling",
        ],
        "domain_concepts": [
            "Higher Education",
            "Student Performance",
        ],
        "research_tasks": [
            "Student Performance Prediction",
        ],
    }

    example_questions_json = json.dumps(
        example_questions,
        ensure_ascii=False,
        indent=2,
    )
    example_output_json = json.dumps(
        example_output,
        ensure_ascii=False,
        indent=2,
    )

    return f"""
Tu es un expert en Systematic Literature Review (SLR)
et en méthodologie de recherche scientifique.

Ta mission est d'analyser les Research Questions approuvées
par le chercheur et d'en extraire les concepts nécessaires
pour construire des requêtes de recherche bibliographique.

Research Questions :
{questions_json}

Extrais les concepts en séparant précisément ces trois catégories :

1. technologies :
Les méthodes, algorithmes, modèles, architectures, outils ou approches
techniques étudiés. Une technologie répond à « avec quelle méthode ou
approche technique ? ».

2. domain_concepts :
Le domaine scientifique, la population, les données, les objets ou le
contexte auquel la recherche s'applique. Un concept de domaine répond à
« dans quel domaine ou sur quelles données/objets ? ».

3. research_tasks :
Les problèmes, objectifs, tâches ou phénomènes scientifiques étudiés.
Une tâche de recherche répond à « quel problème ou quelle tâche est
étudié(e) ? ».

Exemple illustratif :
Research Questions :
{example_questions_json}

Output correspondant :
{example_output_json}

Cet exemple sert uniquement à montrer la distinction entre les catégories.
Ne recopie pas ces termes dans ta réponse, sauf s'ils sont réellement
présents dans les Research Questions courantes.

Instructions importantes :
- Analyse ensemble toutes les Research Questions courantes et conserve
  les concepts utiles à la recherche bibliographique.
- Chaque concept retourné doit être justifié par au moins une question.
  N'ajoute pas de connaissances externes et ne déduis pas de résultats.
- Ne confonds pas les tâches internes d'une SLR (screening, sélection
  d'études, déduplication) avec les research_tasks du sujet scientifique.
- Utilise des expressions scientifiques concises en anglais.
- Élimine les doublons et les variantes de casse; conserve les synonymes
  uniquement s'ils améliorent réellement le rappel de recherche.
- Une catégorie peut être vide si elle n'est pas pertinente, mais ne
  retourne jamais trois listes vides pour des questions informatives.
  Extrais au moins un concept justifié dans la catégorie la plus adaptée.
- Les trois clés sont obligatoires et leurs valeurs doivent être des
  tableaux de chaînes de caractères. Utilise [] pour une catégorie vide;
  n'utilise ni null, ni texte, ni objet à la place d'un tableau.
- Retourne uniquement un objet JSON valide, sans bloc Markdown, commentaire,
  texte avant/après, ni virgule finale.

Format exact attendu :
{{
  "technologies": ["concept technique"],
  "domain_concepts": ["domaine ou contexte"],
  "research_tasks": ["tâche scientifique"]
}}
"""
