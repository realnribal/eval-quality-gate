# eval-quality-gate

[![CI Offline & Quality Gate](https://github.com/realnribal/eval-quality-gate/actions/workflows/ci-offline.yml/badge.svg)](https://github.com/realnribal/eval-quality-gate/actions/workflows/ci-offline.yml)

**Rapports de recette en ligne (GitHub Pages) :**
- [PV Baseline v1 — Décision GO (mode CI mock)](https://realnribal.github.io/eval-quality-gate/)
- [Démo Régression v2 — Blocage NO-GO](https://realnribal.github.io/eval-quality-gate/nogo_demo.html)
- [Campagne réelle Hugging Face (60 cas — Llama-3.1-8B jugé par Qwen2.5-72B)](https://realnribal.github.io/eval-quality-gate/hf_v1.html)


Kit de recette fonctionnelle et porte de qualité CI/CD pour chatbot RAG.

## Objectif

Appliquer la discipline de recette des systèmes critiques (IVVQ) aux solutions d'IA générative :
- Curation du corpus avant indexation (détection de doublons et d'incohérences)
- 60 cas de tests fonctionnels écrits à la main en YAML (dont 15 issus d'un atelier métier simulé)
- Évaluation multi-critères (pertinence, cohérence, exhaustivité, fidélité aux sources) par juge LLM et revue humaine (accord mesuré par kappa de Cohen)
- Porte de non-régression automatisée dans GitHub Actions
- Génération d'un PV de recette HTML avec décision **GO / NO-GO**
