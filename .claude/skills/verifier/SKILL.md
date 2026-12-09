---
name: verifier
description: Vérification complète avant de rendre un changement - tests, non-régression de l'exemple contre la référence enregistrée, exemple de bout en bout avec figures. À utiliser après toute modification du package esmda ou de l'exemple, avant commit.
---

# Vérifier un changement

Dans l'ordre, sans sauter d'étape ; s'arrêter au premier échec et le rapporter tel quel.

1. **Tests**, non-régression comprise :
   ```bash
   source .venv/bin/activate && pytest -q
   ```
   - `test_core.py` en échec : le cœur ES-MDA est faux. Ne jamais élargir ses tolérances.
   - `test_non_regression.py` en échec : les résultats de l'exemple ont changé. Si ce
     n'était **pas voulu**, c'est une régression : chercher la cause. Si c'était voulu
     (changement de méthode, de tirage…), le dire à l'utilisateur avec l'ampleur de
     l'écart, et ne régénérer (`python tests/test_non_regression.py`) qu'avec son accord ;
     la nouvelle référence se committe avec le changement, raison dans le message.
2. **Exemple de bout en bout**, comme un utilisateur :
   ```bash
   rm -rf exemple/resultats
   esmda check exemple/config.yaml && esmda run exemple/config.yaml \
     && esmda results exemple/config.yaml --verite exemple/mesures/parametres_vrais.npz
   ```
   Regarder `exemple/esmda_check.png` et `exemple/resultats/resultats_*.png` (outil Read) :
   axes nommés, bandes plausibles, vérité dans la bande du posterior (figure ; pour les scalaires, aussi dans le résumé texte).
3. **Sans matplotlib** si `report.py` a changé : l'outil doit afficher les résumés sans
   planter (environnement temporaire sans matplotlib, ou import bloqué).
4. **Documentation** : README, `exemple/config.yaml` (commentaires), `exemple/calcul.yaml`
   et `docs/decisions.md` disent-ils encore vrai ? `grep` les anciens noms si un nom a changé.

## Compte rendu

Une ligne par étape : réussi / échoué (avec la sortie utile). Donner les chiffres de
`esmda results` **lus dans la sortie**, jamais de mémoire.
