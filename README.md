# eval-quality-gate

Kit de recette fonctionnelle et porte de qualité CI/CD pour chatbot RAG.

## Objectif

Appliquer la discipline de recette des systèmes critiques (IVVQ) aux solutions d'IA générative :
- Curation du corpus avant indexation (détection de doublons et d'incohérences)
- 60 cas de tests fonctionnels écrits à la main en YAML (dont 15 issus d'un atelier métier simulé)
- Évaluation multi-critères (pertinence, cohérence, exhaustivité, fidélité aux sources) par juge LLM et revue humaine (accord mesuré par kappa de Cohen)
- Porte de non-régression automatisée dans GitHub Actions
- Génération d'un PV de recette HTML avec décision **GO / NO-GO**
