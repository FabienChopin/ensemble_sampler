---
name: decision
description: Ajouter, modifier ou changer le statut d'un point de conception dans docs/decisions.md (décidé, ouvert, plus tard, rejeté). À utiliser dès que le développeur tranche un choix, note une idée « pour plus tard » ou abandonne une piste.
---

# Mettre à jour docs/decisions.md

Le document est en anglais. Chaque point existe à **trois endroits**, qui doivent rester
cohérents :

1. **Le nœud Mermaid**, sous sa branche (`WF` workflow, `PAR` paramètres, `DAT` données,
   `ALG` algorithme, `UX` expérience utilisateur, `VAL` validation) :
   `    PAR --> P24["✅ Texte court<br/>sur deux lignes"]`
   Identifiant : préfixe de la branche + numéro libre suivant (chercher le plus grand existant).
2. **La ligne `class … <statut>`** en bas du diagramme : `done`, `open`, `later` ou
   `rejected`. Un identifiant figure dans **une seule** de ces lignes : en changeant de
   statut, le retirer de l'ancienne.
3. **La ligne du tableau** dans la section « Details » correspondante :
   `| ✅ | Titre | Explication : quoi, pourquoi, date (AAAA-MM-JJ) si décision du développeur |`

Emoji ↔ statut : ✅ done, ❓ open, 🕓 later, ❌ rejected. L'emoji du nœud et celui de la
ligne du tableau doivent correspondre au statut de la ligne `class`.

## Règles

- Une décision **remplacée** : mettre à jour la ligne existante (en notant ce qu'elle
  remplace), ne pas en ajouter une contradictoire.
- Une piste **abandonnée** reste, en ❌, avec la raison : elle évite de la reproposer.
- Écrire la décision du développeur, pas l'interprétation : citer ses mots si ambigu. Dans le document, il est « the developer » (« developer decision », « developer: « … » »), jamais « the user » : « user » désigne les ingénieurs qui se servent d'esmda.

## Vérification

Après modification, vérifier qu'aucun identifiant n'est dans deux lignes `class`, et que
chaque nœud a une ligne `class` :

```bash
python3 - <<'PY'
import re
s = open("docs/decisions.md", encoding="utf-8").read()
nodes = set(re.findall(r"--> (\w+)\[", s)) - {"WF", "PAR", "DAT", "ALG", "UX", "VAL"}
classed = [i for l in re.findall(r"^    class (\S+) \w+$", s, re.M) for i in l.split(",")]
dup = {i for i in classed if classed.count(i) > 1}
print("sans statut :", sorted(nodes - set(classed)) or "aucun")
print("statut double :", sorted(dup) or "aucun")
print("statut sans nœud :", sorted(set(classed) - nodes) or "aucun")
PY
```
