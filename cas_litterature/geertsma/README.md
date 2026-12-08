# Subsidence de Geertsma (dageo)

Source : `examples/geertsma_parameter_estimation.py` de dageo (github.com/tuda-geo/dageo) ;
modèle de disque de Geertsma (1973) tel qu'implémenté par dageo (`dageo/geertsma.py`,
recopié dans `geertsma.py` sans sa dépendance torch, licence Apache-2.0).
5 paramètres à prior uniforme (profondeur, rayon, épaisseur, cm, ν) ; subsidence mesurée
sur une grille 21 × 21 (441 points), bruit 0,5 mm ; Ne = 100 ; α = 4 quatre fois.

```bash
python generer_mesures.py     # mesures/subsidence.txt, mêmes tirages que l'exemple
esmda run config.yaml
python comparer.py            # référence par importance, dageo ; demande dageo (~35 s)
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 4.
