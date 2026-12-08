# Essai de pompage, solution de Theis (genES-MDA)

Source : exemple `Examples/Examples_book/Test1_WellFunction` de genES-MDA
(github.com/ValeriaTodaro/genES-MDA ; Todaro et al., Computers & Geosciences 167, 2022).
T ~ U(1e-5 ; 1e-3) m²/s, S ~ U(1e-6 ; 1e-5) ; 120 rabattements à r = 15 m (Q = 5e-4 m³/s),
variance d'erreur 1e-6 ; Ne = 30 ; 4 itérations. Modèle réécrit d'après la formule de Theis
(`theis.py`) ; mesures reprises du fichier `Obs.txt` de l'exemple.

```bash
esmda run config.yaml
python comparer.py            # posterior exact (grille)
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 7.
