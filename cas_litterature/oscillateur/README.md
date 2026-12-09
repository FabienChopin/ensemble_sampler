# Oscillateur anharmonique (iterative_ensemble_smoother ; Asch, Bocquet & Nodet § 6.3.4)

Source : `docs/source/Oscillator.py` d'iterative_ensemble_smoother.
x_{k+1} = x_k (2 + ω² − λ² x_k²) − x_{k−1}, x_0 = 0, x_1 = 1, k < 2500 ; ω ~ U(0,025 ; 0,045),
λ ~ U(0,0002 ; 0,0004) ; 50 mesures (k = 0, 50, …, 2450), écart-type propre max(5 ; 0,2 |x|) ;
Ne = 100 ; l'exemple utilise α = [8, 4, 2, 1] (esmda : α = 4 quatre fois).

```bash
python generer_mesures.py     # mesures/x.txt (déjà fourni) : k, x, sigma propre à chaque mesure
esmda run config.yaml         # une série, « sigma: derniere_colonne »
python comparer.py            # posterior exact (grille) et ies ; demande iterative_ensemble_smoother
```

Résultats et incidents : `docs/rapport_cas_litterature.md`, cas 3.
