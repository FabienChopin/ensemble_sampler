# esmda : ES-MDA autour de n'importe quel code de calcul

Outil interne (pour l'auteur et son entreprise) : inversion ES-MDA d'un code de calcul
externe, piloté par fichiers. Interface utilisateur (YAML, messages, README) en **français**.

## Commandes

```bash
source .venv/bin/activate
pytest                                   # ~10 min, dont ~7 pour la non-régression de l'exemple
python tests/test_non_regression.py      # régénère la référence (changement de résultats VOULU)
esmda check|run|results exemple/config.yaml   # exemple complet : rm -rf exemple/resultats d'abord
```

## Règles fermes

- **Dépendances** : numpy, scipy, pyyaml ; matplotlib optionnel. Rien d'autre sans accord.
- **esmda ne connaît pas le code de calcul.** Seule frontière, par itération :
  `parametres.npz` (écrit par esmda) et `sorties.npz` (écrit par les commandes de
  `calcul.yaml`), dont le contenu est désigné par les **noms du YAML** (« nom »,
  « nom.abscisse »). Positions de capteurs, placeholders, pas de temps : côté adaptateur.
- **Lancement du code** : uniquement dans `calcul.yaml` (fichier « dev »), jamais dans le
  YAML de l'inversion. `esmda run` contient toute la boucle.
- **Pas de code propre au cluster** (SLURM, ccc_msub…) : tout doit tourner sur un PC ;
  le simulateur jouet de `exemple/` tient lieu de code.
- **Non-régression** : un changement ne doit pas modifier les résultats, sauf intention
  explicite. On compare à `tests/reference/exemple.npz`, jamais à des chiffres de mémoire.
  Si les résultats changent volontairement : régénérer, et dire pourquoi dans le commit.
- **Cœur ES-MDA** : `tests/test_core.py` (formule d'Emerick & Reynolds 2013, aux arrondis
  près) doit rester vert.
- **Tests** : ils testent le code (valeurs exactes, erreurs, fichiers), pas les propriétés
  statistiques de la méthode (Σ 1/α = 1, couverture à 95 %…) : pas de seuil tiré du chapeau.

## Façon de travailler

- Travailler sur une branche, jamais sur `main`. Commit / push seulement sur demande.
- Proposer le format (YAML, fichiers d'échange) **avant** d'implémenter un changement visible.
- Toute décision de conception va dans `docs/decisions.md` (skill `/decision`).
- Simplicité : pas de couche, d'option ou de fichier généré sans besoin réel.

## Glossaire (ne pas renommer sans décision)

| Terme | Sens |
|---|---|
| m | paramètres d'un membre, gaussiens centrés réduits : ce que met à jour ES-MDA (`m.npy`) |
| valeurs physiques | m converti par la loi du paramètre (`parametres.npz`) |
| loi | `normale`, `lognormale`, `uniforme` (anamorphose) ; pas de normale tronquée |
| bande | `entre`, ou référence ± `pourcent` / `ecart` |
| abscisse | grille d'une courbe (temps, température… : le nom ne sert qu'à l'affichage) |
| sorties | séries mesurées, et courbes calculées correspondantes (`sorties.npz`) |
| d, d_obs, C_D | données prédites (`d.npy`), mesurées, variance du bruit (sigma²) |
| Ne, Na, α | `membres`, `iterations`, α = Na à chaque itération |
| développeur | l'auteur d'esmda, qui en décide (« developer » dans `docs/decisions.md` et les commits) |
| utilisateur | ingénieur qui se sert d'esmda, souvent pas statisticien ; jamais le développeur |
| adaptateur | scripts de l'utilisateur entre les `.npz` et son code (ex. `exemple/adaptateur/`, autour du faux code `exemple/code_jouet/thermo1d`) |

## Où est quoi

`esmda/core.py` mise à jour · `prior.py` lois et noyaux · `data.py` mesures et d ·
`config.py` lecture du YAML · `workflow.py` boucle, reprise · `report.py` check / results ·
`cli.py` commandes. Prise en main : `README.md` (court) ; détail : `docs/guide.md` ;
historique des choix : `docs/decisions.md`.
