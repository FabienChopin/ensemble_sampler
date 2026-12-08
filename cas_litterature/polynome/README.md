# Polynôme à priors gaussiens (iterative_ensemble_smoother)

Source : `docs/source/Polynomial.py` d'iterative_ensemble_smoother (github.com/equinor/iterative_ensemble_smoother).
a, b, c ~ N(0, 1) ; y = a x² + b x + c ; 5 mesures bruitées (x = 0, 2, 4, 6, 8), écart-type
propre à chaque mesure (10 % de la vraie valeur) ; Ne = 200 ; α = 5, cinq fois.

```bash
python generer_mesures.py     # mesures/ (déjà fournies), mêmes tirages que l'exemple
esmda run config.yaml
python comparer.py            # posterior exact (Kalman) et ies ; demande iterative_ensemble_smoother
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 2.
