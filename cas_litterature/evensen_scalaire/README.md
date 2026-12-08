# Evensen (IPAM 2017) : un scalaire, modèle linéaire puis non linéaire

Source : exemple `examples/basicESMDA.py` de dageo (github.com/tuda-geo/dageo), qui
reproduit les pages 34 et 38 de l'exposé de G. Evensen à l'IPAM (2017).
Prior x ~ N(1, 1) ; y = x(1 + βx²) ; une donnée y_obs = g(−1) ; σ = 1 ; α = 10, dix fois.

```bash
cd lineaire     && esmda run config.yaml && cd ..
cd non_lineaire && esmda run config.yaml && cd ..
python comparer.py          # posterior exact (Bayes sur une grille) et dageo ; demande dageo
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 1.
