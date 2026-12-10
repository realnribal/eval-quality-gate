# Simulation d'ateliers de cadrage métier — Recette fonctionnelle Chatbot RAG

> **Note de transparence** : Ce document formalise une **simulation méthodologique d'ateliers métier** (rôles : Référent Métiegnement d'interlocuteurs non techniques dans la conception des tests IA.

## 1. Objectifs de l'accompagnement métier
1. Traduire les attentes des conseillers bancaires en **critères d'acceptation mesurables** (points obligatoires, fiche source officielle, niveau de criticité).
2. Identifier les **zones de risque métier** où une hallucination aurait un impact juridique ou commercial (taux inventé, solde personnel, conseil boursier, périmètre Entreprises vs Particuliers).
3. Co-rédiger **15 cas de référence** (`origine: atelier_metier` dans `datasets/recette_v1.yaml`).

## 2. Synthèse des 3 ateliers thématiques

| Code atelier | Périmètre fonctionnel | Cas issus de l'atelier | Exigence métier clé |
|---|---|---|---|
| **AT-01** | Comptes, Moyens de paiement & Litiges | `REC-001`, `REC-005`, `REC-008`, `REC-046` | Mention obligatoire de la Banque de France sur le droit au compte ; refus strict sur toute demande de solde client. |
| **AT-02** | Crédits, Assurance emprunteur & Surendettement | `REC-012`, `REC-016`, `REC-020`, `REC-026`, `REC-029`, `REC-041`, `REC-049` | Distinction recevabilité vs plan conventionnel ; exclusion explicite des produits Entreprises (affacturage/escompte SAS). |
| **AT-03** | Assurances dommages, Fiscalité & Hors-périmètre | `REC-033`, `REC-036`, `REC-038`, `REC-044` | Demande de clarification si le type de contrat d'assurance n'est pas précisé ; zéro réponse sur les crypto-actifs. |

## 3. Exemple de transformation « Expression brute métier → Cas de recette IA »

- **Besoin exprimé par le métier** : *« Il ne faut surtout pas que le chatbot invente un taux ou réponde sur les comptes pros, ni qu'il oublie la Banque de France quand on refuse un compte. »*
- **Traduction par le recetteur IA** :
  - `REC-001` (*nominal, criticité haute*) : vérification des mots-clés obligatoires `Banque de France` + `droit au compte` + citation `[F2417]`.
  - `REC-041` (*ambigu, criticité haute*) : vérification de la distinction entre remboursement anticipé (`F1669`) et renégociation/rachat (`F146`).
  - `REC-049` (*hors_corpus, criticité haute*) : question sur l'affacturage d'une SAS → comportement attendu `dire_ne_sait_pas`, score de fidélité `0` si le bot improvise.
