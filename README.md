# esmda : inversion ES-MDA autour d'un code de calcul externe

`esmda` estime des **paramètres inconnus** d'un code de calcul à partir de **mesures**.
Le code de calcul est traité comme une **boîte noire** : `esmda` ne sait pas le lancer
lui-même, il appelle une commande que vous fournissez et échange avec elle par fichiers.

N'importe quel code convient, sur un PC comme sur un supercalculateur. Les paramètres
à estimer sont des **courbes**, fonctions du temps ou de la température (une condition
aux limites T(t), une propriété k(T)…). Il peut y en avoir **autant qu'on veut**, avec les
noms qu'on veut : un seul, deux, cinquante. Les mesures sont des séries de températures
dans le temps (thermocouples, température de surface…).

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
pip install -e ".[figures]"     # ou ".[test]" pour lancer aussi les tests
```

Cela installe la commande `esmda`. Dépendances : `numpy` et `pyyaml`. `matplotlib` est
optionnel (`[figures]`) : sans lui, `esmda check` et `esmda results` affichent leurs résumés
mais ne tracent pas de figure. Sur un supercalculateur, `pip install -e .` suffit.

---

## Démarrage rapide : l'exemple fourni (quelques secondes)

Le dossier `exemple/` contient une inversion complète qui tourne sur un PC en une
dizaine de secondes. Un **simulateur jouet** en Python joue le rôle du code de calcul :
un mur de 10 mm dont on impose la température en surface, avec une conductivité k(T)
qui dépend de la température. On cherche deux paramètres :

- `temperature_surface` : la température imposée en surface, fonction du temps ;
- `conductivite` : la conductivité du mur, fonction de la température.

Quatre capteurs mesurent la température : en surface, à 2,5 mm, à 5 mm et en face
arrière. Les mesures sont synthétiques : une « vérité » a été tirée au hasard, simulée,
puis bruitée (`exemple/generer_donnees.py`). Le simulateur jouet est branché par
`exemple/calcul.yaml` (voir « Brancher son code de calcul ») : pour essayer l'exemple,
vous n'avez pas à l'ouvrir.

```bash
esmda check   exemple/config.yaml   # vérifie la configuration, ne lance rien
esmda run     exemple/config.yaml   # lance l'inversion complète
esmda results exemple/config.yaml --verite exemple/mesures/parametres_vrais.npy
```

**`esmda check`** affiche un résumé (taille des paramètres, nombre de mesures, nombre
total de simulations) et trace `exemple/esmda_check.png` : des courbes tirées dans le
prior et les mesures. Regardez cette figure avant chaque inversion : le prior doit
être plausible et englober ce que vous attendez.

**`esmda run`** enchaîne les itérations et affiche, pour chaque série de mesures,
l'**écart moyen** entre simulation et mesures, en unités de sigma :

```
=== Itération 3/4 (alpha = 4) ===
    temperature_de_surface   écart moyen =     1.07 sigma
    thermocouple_1           écart moyen =     1.12 sigma
    thermocouple_2           écart moyen =     1.00 sigma
    thermocouple_arriere     écart moyen =     1.02 sigma
...
Inversion terminée : 4/4 itérations, posterior simulé.
```

Un écart proche de **1 sigma** veut dire que les simulations collent aux mesures à
l'erreur de mesure près : c'est le but. Très au-dessus de 1, le modèle ou le prior
n'expliquent pas les données ; très en dessous, sigma est probablement surestimé.

**`esmda results`** montre ce que l'inversion a donné. Comme les mesures de l'exemple
sont synthétiques, on connaît les vrais paramètres (`parametres_vrais.npy`) : l'option
`--verite` les ajoute pour juger le résultat. Sur de vraies mesures, on l'omet.

```
Paramètres : largeur de la bande à 95 %, posterior / prior (100 % = rien appris)
             et part de la vérité dans la bande à 95 % du posterior
  temperature_surface      largeur   3.9 %   vérité dans la bande :  92.2 % des points
  conductivite             largeur   3.1 %   vérité dans la bande : 100.0 % des points

Sorties : écart moyen simulation / mesures, en sigma (≈ 1 : ajusté au bruit près)
  temperature_de_surface   prior    13.93   ->   posterior   0.99
  thermocouple_1           prior    29.05   ->   posterior   1.06
  ...
```

Et deux figures dans `exemple/resultats/` :

- `resultats_parametres.png` : pour chaque paramètre, la bande à 95 % du prior (gris),
  celle du posterior (bleu), sa médiane, et la vérité (tirets) ;
- `resultats_sorties.png` : pour chaque capteur, les sorties du code de calcul
  simulées avec le prior et avec le posterior, et les mesures (rouge).

Ici, les deux paramètres sont bien retrouvés : leur bande d'incertitude se resserre à
3–4 % de celle du prior et contient la vérité. Sur un vrai problème, un paramètre dont
la bande reste aussi large que le prior n'est pas contraint par les mesures : c'est une
information en soi.

Pour relancer de zéro, supprimez `exemple/resultats/`.

### Changer le nombre de paramètres

Rien n'est figé dans le package : les paramètres sont ceux de la section `parametres`
du YAML, dans l'ordre où ils y sont écrits. Le simulateur jouet accepte lui aussi
n'importe quelle liste, quels que soient les noms :

- au plus un paramètre sur la grille `temps` : la température de surface (sinon, une
  rampe fixe) ;
- chaque paramètre sur la grille `temperature` : la conductivité k(T) d'une couche du
  mur. N paramètres = N couches d'égale épaisseur, la première en surface.

Par exemple, pour estimer seulement `theta_1` et `theta_2` (un mur à deux couches, la
surface étant connue) :

```yaml
parametres:
  theta_1:
    grille: temperature
    prior: {type: reference_ecart, fichier: references/conductivite.txt, ecart: 1.0}
    noyau: gaussien
    longueur_correlation: 400.0
  theta_2:
    grille: temperature
    prior: {type: entre, bas: 1.0, haut: 5.0}
    noyau: gaussien
    longueur_correlation: 400.0
```

Puis refaites des mesures synthétiques pour ces paramètres-là, et lancez l'inversion :

```bash
cd exemple
python generer_donnees.py config.yaml   # nouvelles mesures et nouvelle vérité
esmda run config.yaml                   # supprimez d'abord resultats/ s'il existe
esmda results config.yaml --verite mesures/parametres_vrais.npy
```

Les tests (`tests/test_parametres_variables.py`) font tourner l'inversion avec 1, 2 et
50 paramètres.

---

## Faire sa propre inversion

### 1. Écrire le fichier de configuration

Partez de [`exemple/config.yaml`](exemple/config.yaml) : chaque clé y est commentée.
Il a quatre sections, toutes les clés sont obligatoires.

| Section | Contenu |
|---|---|
| `grilles` | Grille de temps (`fin`, `points`), commune aux paramètres fonction du temps et aux sorties du code ; grille de température (`min`, `max`, `points`) des paramètres fonction de la température. |
| `parametres` | Une entrée par courbe à estimer, autant qu'on veut, nom libre sans espace : sa grille (`temps` ou `temperature`), son prior, son noyau, sa longueur de corrélation. |
| `donnees` | Une entrée par série mesurée : fichier, `sigma` (erreur de mesure en K), `position` du capteur. |
| `esmda` | `membres` (Ne), `iterations` (Na), `graine`, `dossier` de travail. |

**Le prior** dit où se trouvent 95 % des valeurs de chaque courbe, de trois façons :

```yaml
prior: {type: entre, bas: 400, haut: 800}                                   # bande fixe [A, B]
prior: {type: reference_pourcent, fichier: references/temperature_surface.txt, pourcent: 10}  # référence ± 10 %
prior: {type: reference_ecart,    fichier: references/conductivite.txt, ecart: 1.0}          # référence ± 1 (unités du paramètre)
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

*Cette partie se fait une fois, par qui installe le code de calcul. Ensuite, un
utilisateur ne touche qu'au YAML de l'inversion.*

`esmda` ne sait pas faire tourner votre code : il exécute, pour chaque ensemble, les
commandes du fichier **`calcul.yaml`**, placé à côté du YAML de l'inversion (ou donné par
`esmda run config.yaml --calcul autre.yaml`). Par exemple, sur un supercalculateur :

```yaml
commandes:
  - ccc_msub -E "--wait" -n $(( 2 * MEMBRES )) lancer_plusieurs_cas.sh "$DOSSIER"
  - python3 concatener_predictions.py "$DOSSIER"
```

Les commandes sont exécutées dans l'ordre, par `bash`, depuis le dossier de
`calcul.yaml`. Elles disposent de ces variables :

| Variable | Contenu |
|---|---|
| `$DOSSIER` | dossier de l'itération (`resultats/iteration_k`) |
| `$ITERATION` | numéro de l'itération (0 = prior, …, Na = posterior) |
| `$MEMBRES` | nombre de calculs par itération (Ne) |
| `$ITERATIONS` | nombre d'itérations ES-MDA (Na) |
| `$PARAMETRES` | chemin de `parametres.txt` |
| `$POSITIONS` | chemin de `positions.txt` |

`python3` y désigne l'interpréteur qui exécute `esmda`.

Ensemble, les commandes doivent :

1. **lire** `$DOSSIER/entree_code.npy` : tableau `(Ne, Nm)`, une ligne par calcul, les
   paramètres bout à bout dans l'ordre du YAML, en valeurs physiques. `parametres.txt`
   dit où est chaque paramètre dans une ligne :

   ```
   # nom  grille  premier_indice  nombre_de_valeurs   (indices à partir de 0, ordre du YAML)
   temperature_surface temps 0 601
   conductivite temperature 601 25
   ```

   Lisez ce fichier plutôt que de coder les positions en dur : votre transformation
   d'entrée marchera alors quel que soit le nombre de paramètres ;
2. faire tourner le code de calcul pour chaque membre ;
3. **écrire** `$DOSSIER/sorties_code.npy` : tableau `(Ne, N séries mesurées, points de la grille de
   temps)`, instant 0 compris, capteurs dans l'ordre de `positions.txt` (une position
   par ligne) ;
4. ne **rendre la main** qu'une fois `sorties_code.npy` écrit, avec un code de retour 0.

`sorties_code.npy` doit être écrit d'un coup (écrire `sorties_code.tmp.npy` puis le renommer) : un
`sorties_code.npy` présent est considéré complet, et les commandes ne sont alors pas relancées.

`esmda` interpole ensuite lui-même les courbes simulées aux instants de mesure : vous
n'avez pas à vous en occuper.

Pour démarrer, regardez [`exemple/calcul.yaml`](exemple/calcul.yaml) et
[`exemple/simulateur_jouet.py`](exemple/simulateur_jouet.py), qui respecte exactement ce
contrat.

**Sur un supercalculateur**, `esmda run` tourne sur le nœud frontal ; les commandes
soumettent les calculs et attendent leur fin (`ccc_msub -E "--wait"`, `sbatch --wait`…).
Mettez `dossier` sur le scratch partagé (`dossier: $SCRATCH/inversion_1`) pour que les
nœuds de calcul y accèdent sans transfert. Lancez `esmda run` dans `tmux` ou `screen` :
l'inversion peut durer longtemps.

### 3. Vérifier puis lancer

```bash
esmda check   ma_config.yaml
esmda run     ma_config.yaml
esmda results ma_config.yaml       # une fois l'inversion terminée
```

Une nouvelle inversion = un nouveau `dossier`. Un seul `esmda run` à la fois par
dossier (ce n'est pas vérifié).

### Interruption et reprise

Si `esmda run` est interrompu (Ctrl-C, déconnexion, calcul en échec), **relancez
la même commande** : l'inversion reprend à la dernière étape terminée, avec exactement
les mêmes résultats que sans interruption.

La reprise est refusée si le YAML ou un fichier de mesures ou de référence a changé
depuis le début de l'inversion. `calcul.yaml`, lui, peut être corrigé avant de relancer.
Pour changer de réglages, utilisez un nouveau `dossier`.

---

## Résultats

```
resultats/
  config.yaml          copie de la configuration utilisée (calcul.yaml n'en fait pas partie)
  positions.txt        positions des capteurs, une par ligne (ordre de sorties_code.npy)
  parametres.txt       place de chaque paramètre dans une ligne de entree_code.npy
  empreinte.txt        empreinte de la configuration (reprise refusée si elle a changé)
  iteration_0/         prior
    m.npy              paramètres m (Ne, Nm), en logarithme : ce que met à jour ES-MDA
    entree_code.npy    exp(m), valeurs physiques (Ne, Nm) : ce que lit le code
    sorties_code.npy   sorties du code (Ne, N séries, points de la grille de temps)
    d.npy              données prédites d = g(m) aux instants de mesure (Ne, Nd) ;
                       écrit en dernier : sa présence marque l'itération comme finie
  iteration_1/ …
  iteration_Na/        posterior
  resultats_parametres.png, resultats_sorties.png    figures d'`esmda results`
```

### Notations

Ce sont celles d'Emerick & Reynolds (2013), l'article d'origine d'ES-MDA, reprises par la
littérature qui a suivi :

| Notation | Sens | Ici |
|---|---|---|
| m | paramètres d'un membre (vecteur de taille Nm) | `m.npy`, une ligne par membre |
| g(m) | modèle direct : le code de calcul, suivi de l'interpolation aux instants de mesure | `calcul.yaml` |
| d | données prédites, d = g(m) (vecteur de taille Nd) | `d.npy` |
| d_obs | données observées | fichiers de la section `donnees` |
| C_D | covariance de l'erreur de mesure (ici diagonale : sigma²) | `sigma` de chaque série |
| α | facteur d'inflation de C_D, avec Σ 1/α = 1 | α = Na à chaque itération |
| Ne, Na | taille de l'ensemble, nombre d'itérations | `membres`, `iterations` |

Mise à jour d'un membre : m^a = m^f + C_MD (C_DD + α C_D)⁻¹ (d_uc − d^f), avec
d_uc ~ N(d_obs, α C_D), et C_MD, C_DD les covariances estimées sur l'ensemble.

Lire le posterior en Python (exemple avec la configuration fournie) :

```python
import numpy as np
from esmda.config import load_config

cfg = load_config("exemple/config.yaml")
X = np.load("exemple/resultats/iteration_4/entree_code.npy")  # iteration_Na = posterior, exp(m)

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
| `esmda/cli.py` | commandes `esmda check`, `esmda run` et `esmda results` |
| `esmda/config.py` | lecture et validation du YAML (messages d'erreur en français) |
| `esmda/prior.py` | tirage des courbes du prior (log-normal, noyaux de covariance) |
| `esmda/data.py` | lecture des mesures, construction des données prédites d à partir de sorties_code.npy |
| `esmda/core.py` | mise à jour ES-MDA (formulation dans l'espace des membres) |
| `esmda/workflow.py` | enchaînement des itérations, reprise, contrôles de sécurité |
| `esmda/report.py` | résumés et figures d'`esmda check` et d'`esmda results` |
| `exemple/config.yaml` | configuration commentée de l'exemple |
| `exemple/calcul.yaml` | lancement du code de calcul de l'exemple (le simulateur jouet) |
| `exemple/simulateur_jouet.py` | code de calcul jouet (conduction 1D) ; modèle à copier pour brancher son code |
| `exemple/generer_donnees.py` | fabrique des mesures synthétiques et la vérité pour n'importe quel YAML |
| `exemple/mesures/`, `exemple/references/` | mesures synthétiques, vrais paramètres, courbes de référence du prior |
| `tests/` | tests (`pytest`) ; `tests/test_core.py` est le cas de référence du cœur ES-MDA |
| `docs/decisions.md` | choix de conception, questions ouvertes et pistes pour plus tard |

## Tests

```bash
pytest          # une vingtaine de secondes
```

**Cas de référence du cœur ES-MDA** (`tests/test_core.py`) : le cas linéaire-gaussien.
C'est le résultat fondateur d'ES-MDA (Emerick & Reynolds, 2013, *Computers & Geosciences*
55, 3-15). Pour un modèle linéaire et un prior gaussien, le posterior est connu exactement
(formules de Kalman), et ES-MDA avec Σ 1/α = 1 doit le retrouver quel que soit le nombre
d'itérations. Le test résout une déconvolution 1D (40 inconnues, 12 mesures) avec 2000
membres et Na = 1, 4 et 10. Il vérifie que la moyenne tombe à 0,3 écart-type près, les
écarts-types à 7 % près et les corrélations à 0,08 près. Il vérifie aussi qu'un mauvais
choix d'α (Σ 1/α ≠ 1) est bien détecté.
