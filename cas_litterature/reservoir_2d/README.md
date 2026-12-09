# Réservoir 2D (dageo) — cas NON supporté, contournement documenté

Source : `examples/basicreservoir.py` de dageo (github.com/tuda-geo/dageo), simulateur et
générateur de champs de dageo 1.1.2. Log-perméabilité sur une grille 30 × 25, prior gaussien
2D anisotrope ; pression mesurée dans une cellule à 11 instants ; Ne = 100 ; α = 4 quatre fois.

esmda n'a pas de champ 2D : le champ est déclaré comme une « courbe » sur le numéro de
cellule, ce qui donne un prior faux (corrélation en bandes). Voir le rapport, incident 12.

```bash
python generer_mesures.py     # demande dageo
esmda run config.yaml         # lancer esmda depuis un environnement qui contient dageo (incident 13)
python comparer.py            # dageo comme dans l'exemple, et comparaison.png
```
