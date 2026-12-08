# esmda : inversion ES-MDA autour d'un code de calcul externe

`esmda` estime des **paramètres inconnus** d'un code de calcul à partir de **mesures**.
Le code de calcul est traité comme une **boîte noire** : `esmda` ne sait pas le lancer
lui-même, il appelle une commande que vous fournissez et échange avec elle par fichiers.

Cas d'usage visé : un code thermique 1D (Fortran) sur supercalculateur, dont on veut
retrouver le **terme source** T(t) et des **propriétés** θ0(T), θ1(T), θ2(T) à partir de
températures mesurées (thermocouples, température de surface…).

La méthode est **ES-MDA** (*Ensemble Smoother with Multiple Data Assimilation*,
Emerick & Reynolds, 2013) :

1. on tire au hasard `Ne` jeux de paramètres plausibles : le **prior** (l'ensemble) ;
2. on simule les `Ne` membres ;
3. on corrige chaque membre pour rapprocher ses sorties simulées des mesures ;
4. on recommence `Na` fois, puis on simule l'ensemble final : le **posterior**.

Le posterior est un ensemble de `Ne` jeux de paramètres compatibles avec les mesures :
sa moyenne donne une estimation, sa dispersion donne l'incertitude.

---

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/FabienChopin/ensemble_sampler.git
cd ensemble_sampler
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Cela installe la commande `esmda` (et `pytest` pour les tests).

---

## Démarrage rapide : l'exemple fourni (quelques secondes)

Le dossier `exemple/` contient une inversion complète qui tourne sur un PC : un
**simulateur jouet** en Python remplace le vrai code Fortran, et les mesures ont été
générées avec ce simulateur.

```bash
esmda check exemple/config.yaml   # vérifie la configuration, ne lance rien
esmda run   exemple/config.yaml   # lance l'inversion complète
```

**`esmda check`** affiche un résumé (taille des paramètres, nombre de mesures, nombre
total de simulations) et trace `exemple/esmda_check.png` : des courbes tirées dans le
prior et les mesures. Regardez cette figure avant chaque inversion : le prior doit
être plausible et englober ce que vous attendez.

**`esmda run`** enchaîne les itérations et affiche, pour chaque série de mesures,
l'**écart moyen** entre simulation et mesures, en unités de sigma :

```
=== Itération 3/4 (alpha = 4) ===
    thermocouple_1           écart moyen =     0.99 sigma
    thermocouple_2           écart moyen =     1.06 sigma
    temperature_de_surface   écart moyen =     0.96 sigma
...
Inversion terminée : 4/4 itérations, posterior simulé.
```

Un écart proche de **1 sigma** veut dire que les simulations collent aux mesures à
l'erreur de mesure près : c'est le but. Très au-dessus de 1, le modèle ou le prior
n'expliquent pas les données ; très en dessous, sigma est probablement surestimé.

Les résultats sont dans `exemple/resultats/` (voir [Résultats](#résultats)). Pour
relancer de zéro, supprimez ce dossier.

---

## Faire sa propre inversion

### 1. Écrire le fichier de configuration

Partez de [`exemple/config.yaml`](exemple/config.yaml) : chaque clé y est commentée.
Il a quatre sections, toutes les clés sont obligatoires.

| Section | Contenu |
|---|---|
| `grilles` | Grille de temps du terme source et des sorties (`fin`, `points`) ; grille de température des courbes θ (`min`, `max`, `points`). |
| `parametres` | Une entrée par courbe à estimer : sa grille, son prior, son noyau, sa longueur de corrélation. |
| `donnees` | Une entrée par série mesurée : fichier, `sigma` (erreur de mesure en K), `position` du capteur. |
| `esmda` | `membres` (Ne), `iterations` (Na), `graine`, `dossier` de travail, commande de `simulation`. |

**Le prior** dit où se trouvent 95 % des valeurs de chaque courbe, de trois façons :

```yaml
prior: {type: entre, bas: 400, haut: 800}                                   # bande fixe [A, B]
prior: {type: reference_pourcent, fichier: references/theta_0.txt, pourcent: 10}  # référence ± 10 %
prior: {type: reference_ecart,    fichier: references/theta_1.txt, ecart: 3.0}    # référence ± 3 (unités du paramètre)
```

Les paramètres sont toujours strictement positifs (ES-MDA travaille sur leur
logarithme) : la borne basse de la bande doit être > 0.

**Le noyau** règle l'allure des courbes tirées (`gaussien` très lisses, `matern52`,
`matern32`, `exponentiel` en dents de scie) et la **longueur de corrélation** l'échelle
sur laquelle elles varient (en secondes ou en Kelvin). Ajustez-les en regardant la
figure d'`esmda check`.

**Fichiers texte** (mesures et références) : deux colonnes séparées par des espaces,
lignes commençant par `#` ignorées. Mesures : temps (s) et température (K), temps
strictement croissants, dans l'intervalle `[0, fin]`. Chemins relatifs au YAML.

### 2. Brancher son code de calcul

`esmda run` lance, à chaque itération, la commande `esmda > simulation` du YAML. Elle
est exécutée depuis le dossier du YAML, avec ces remplacements :

| Marqueur | Remplacé par |
|---|---|
| `{dossier}` | dossier de l'itération (`resultats/iteration_k`) |
| `{iteration}` | numéro de l'itération (0, 1, …) |
| `{python}` | l'interpréteur Python qui exécute `esmda` |

Ne mettez pas les marqueurs entre guillemets : `esmda` s'en charge.

La commande doit, pour **tout l'ensemble** :

1. **lire** `{dossier}/x_current.npy` : tableau `(Ne, Nx)`, une ligne par membre, les
   paramètres bout à bout dans l'ordre du YAML (terme source sur la grille de temps,
   puis θ0, θ1, θ2 sur la grille de température), en valeurs physiques ;
2. faire tourner le code de calcul pour chaque membre ;
3. **écrire** `{dossier}/TC.npy` : tableau `(Ne, N capteurs, points de la grille de
   temps)`, instant 0 compris, capteurs dans l'ordre de `positions.txt` (fichier écrit
   par `esmda` dans le dossier parent de `{dossier}`, une position par ligne) ;
4. ne **rendre la main** qu'une fois `TC.npy` écrit, avec un code de retour 0.

`TC.npy` doit être écrit de façon atomique : écrire `TC.tmp.npy` puis le renommer en
`TC.npy`. Un `TC.npy` présent est considéré complet.

`esmda` interpole ensuite lui-même les courbes simulées aux instants de mesure : vous
n'avez pas à vous en occuper.

Le plus simple pour démarrer est de copier
[`exemple/simulateur_jouet.py`](exemple/simulateur_jouet.py), qui respecte exactement ce
contrat, et d'y remplacer la fonction `simulate` par l'appel à votre code.

**Sur un supercalculateur**, `esmda run` tourne sur le nœud frontal, et la commande
soumet les simulations puis attend leur fin, par exemple `sbatch --wait mon_script.sh
{dossier}`. Mettez `dossier` sur le scratch partagé (`dossier: $SCRATCH/inversion_1`)
pour que les nœuds de calcul y accèdent sans transfert. Lancez `esmda run` dans `tmux`
ou `screen` : l'inversion peut durer longtemps.

### 3. Vérifier puis lancer

```bash
esmda check ma_config.yaml
esmda run   ma_config.yaml
```

Une nouvelle inversion = un nouveau `dossier`. Un seul `esmda run` à la fois par
dossier (ce n'est pas vérifié).

### Interruption et reprise

Si `esmda run` est interrompu (Ctrl-C, déconnexion, simulation en échec), **relancez
la même commande** : l'inversion reprend à la dernière étape terminée, avec exactement
les mêmes résultats que sans interruption.

La reprise est refusée si le YAML ou un fichier de mesures ou de référence a changé
depuis le début de l'inversion (seule la commande `simulation` peut être modifiée).
Pour changer de réglages, utilisez un nouveau `dossier`.

---

## Résultats

```
resultats/
  config.yaml          copie de la configuration utilisée
  positions.txt        positions des capteurs (pour l'extracteur)
  etat.json            avancement (reprise)
  iteration_0/         prior
    x_current.npy      paramètres (Ne, Nx)
    u.npy              les mêmes, en logarithme (espace où travaille ES-MDA)
    TC.npy             sorties simulées (Ne, N capteurs, points de temps)
    G.npy              sorties simulées aux instants de mesure (Ne, Nd)
  iteration_1/ …
  iteration_Na/        posterior : x_current.npy, et TC.npy, G.npy simulés
```

Lire le posterior en Python (exemple avec la configuration fournie) :

```python
import numpy as np
from esmda.config import load_config

cfg = load_config("exemple/config.yaml")
X = np.load("exemple/resultats/iteration_4/x_current.npy")   # iteration_Na = posterior

for nom, courbes in cfg["prior"].split(X).items():          # {nom: (Ne, points de la grille)}
    grille = next(c.grid for c in cfg["prior"].curves if c.name == nom)
    moyenne = courbes.mean(axis=0)
    bas, haut = np.percentile(courbes, [2.5, 97.5], axis=0)  # bande à 95 %
    print(f"{nom:14s} {len(grille)} points, moyenne entre {moyenne.min():.3g} et {moyenne.max():.3g}")
```

---

## Organisation du dépôt

| Chemin | Rôle |
|---|---|
| `esmda/cli.py` | commandes `esmda check` et `esmda run` |
| `esmda/config.py` | lecture et validation du YAML (messages d'erreur en français) |
| `esmda/prior.py` | tirage des courbes du prior (log-normal, noyaux de covariance) |
| `esmda/data.py` | lecture des mesures, construction de G à partir de TC.npy |
| `esmda/core.py` | mise à jour ES-MDA (formulation dans l'espace des membres) |
| `esmda/workflow.py` | enchaînement des itérations, reprise, contrôles de sécurité |
| `esmda/check.py` | résumé et figure d'`esmda check` |
| `exemple/` | configuration, mesures synthétiques, références et simulateur jouet |
| `tests/` | tests unitaires (`pytest`) |
| `test_3gauss.py` | cas test 2D de référence : posterior à 3 gaussiennes, ES-MDA comparé à un échantillonnage exact |
| `docs/decisions.md` | choix de conception, questions ouvertes et pistes pour plus tard |

## Tests

```bash
pytest
python test_3gauss.py     # trace test_3gauss.png
```
