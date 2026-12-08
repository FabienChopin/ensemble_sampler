# Régression linéaire par ES-MDA (iterative_ensemble_smoother)

Source : `docs/source/LinearRegression.py` d'iterative_ensemble_smoother. g(x) = A x ;
25 coefficients x ~ N(0, 1) indépendants ; 100 observations, bruit N(0, 1) ; Ne = 30 ; α = 5 cinq fois.

```bash
python generer_mesures.py
esmda run config.yaml
python comparer.py            # posterior exact (Kalman) et ies ; demande iterative_ensemble_smoother
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 6.
