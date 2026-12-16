# esmda : inversion ES-MDA autour d'un code de calcul externe

`esmda` estime des **paramètres inconnus** d'un code de calcul à partir de **mesures**.
Le code de calcul est traité comme une **boîte noire** : `esmda` ne sait pas le lancer
lui-même, il appelle une commande que vous fournissez et échange avec elle par fichiers.
N'importe quel code convient, sur un PC comme sur un calculateur.

Les paramètres sont des **scalaires** ou des **courbes** (une condition aux limites T(t),
une propriété k(T)…), autant qu'on veut, avec les noms qu'on veut. Les mesures sont des
séries (températures de thermocouples dans le temps…) ou des valeurs isolées.

La méthode est **ES-MDA** (*Ensemble Smoother with Multiple Data Assimilation*,
Emerick & Reynolds, 2013) :

1. on tire au hasard `Ne` jeux de paramètres plausibles : le **prior** (l'ensemble) ;
2. on simule les `Ne` membres ;
3. on corrige chaque membre pour rapprocher ses sorties simulées des mesures ;
4. on recommence `Na` fois, puis on simule l'ensemble final : le **posterior**.

Le posterior est un ensemble de `Ne` jeux de paramètres compatibles avec les mesures :
sa moyenne donne une estimation, sa dispersion donne l'incertitude.

## Installation

Python ≥ 3.10. Sur un PC :

```bash
git clone https://github.com/FabienChopin/ensemble_sampler.git
cd ensemble_sampler
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[figures]"     # ou ".[test]" pour lancer aussi les tests
```

Cela installe la commande `esmda`. Dépendances : `numpy`, `scipy` et `pyyaml` ;
`matplotlib` est optionnel : sans lui, `esmda check` et `esmda results` affichent leurs
résumés mais ne tracent pas de figure.

**Sur un calculateur sans accès à internet**, les dépendances viennent du Python du site :

```bash
module load python3          # chargez le module Python du site
                             # (le nom varie, voir « module avail python »)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-index --no-deps --no-build-isolation -e .
```

`--no-deps` est indispensable : sans lui, pip veut vérifier toutes les dépendances (celles
de matplotlib comprises) et échoue faute de pouvoir télécharger. Il ignore aussi
`[figures]` et `[test]` : numpy, scipy, pyyaml, et si besoin matplotlib et pytest, doivent
être fournis par le module. Pour vérifier que les figures fonctionneront :
`python -c "import matplotlib.pyplot, dateutil; print('figures OK')"`.

## Essayer l'exemple (une minute)

`exemple/` contient une inversion complète : un simulateur jouet (un mur chauffé en
surface, de conductivité k(T)) tient lieu de code de calcul, et l'on cherche la
température de surface au cours du temps et la conductivité, à partir de mesures
synthétiques : un pyromètre en surface et trois thermocouples dans le mur, qui meurent
tous au-delà de 1000 K.

```bash
esmda check   exemple/config.yaml   # vérifie la configuration et trace le prior, ne lance rien
esmda run     exemple/config.yaml   # lance l'inversion complète
esmda results exemple/config.yaml --verite exemple/mesures/parametres_vrais.npz
```

Pendant `esmda run`, l'**écart moyen** aux mesures de chaque série s'affiche en unités de
sigma : proche de **1**, les simulations collent aux mesures à l'erreur de mesure près.
`esmda results` compare prior et posterior et écrit ses figures dans
`exemple/resultats/`. Ajoutez `--afficher` à `check` ou `results` pour voir les figures
dans des fenêtres à la taille de l'écran. Pour relancer de zéro, supprimez
`exemple/resultats/`.

## Faire sa propre inversion

Trois fichiers :

| Fichier | Contenu | Écrit par |
|---|---|---|
| `config.yaml` | les paramètres (loi, bande), les mesures (fichier, sigma), Ne et Na | l'utilisateur (partir de [`exemple/config.yaml`](exemple/config.yaml), commenté) |
| `calcul.yaml` | la ou les commandes qui lancent le code de calcul | une fois, par qui installe le code |
| un adaptateur | lit `parametres.npz`, prépare et lance les calculs, écrit `sorties.npz` | une fois, par qui installe le code (modèle : [`exemple/adaptateur/`](exemple/adaptateur/) ; pour un code qui lit un CDL : [`exemple_cdl/adaptateur/`](exemple_cdl/adaptateur/)) |

Puis `esmda check`, `esmda run`, `esmda results`. Une inversion interrompue reprend en
relançant `esmda run`.

## Pour aller plus loin

[`docs/guide.md`](docs/guide.md) détaille tout :

- [l'exemple en détail](docs/guide.md#lexemple-en-détail) : sorties des commandes, lecture des résultats et des figures ;
- [la configuration](docs/guide.md#1-écrire-le-fichier-de-configuration) : lois, bandes, noyaux, mesures scalaires, un sigma par mesure ;
- [brancher son code de calcul](docs/guide.md#2-brancher-son-code-de-calcul) : `calcul.yaml`, le contenu des deux fichiers `.npz`, calculateur ;
- [interruption et reprise](docs/guide.md#interruption-et-reprise), [le dossier de résultats et les notations](docs/guide.md#résultats) ;
- [l'organisation du dépôt](docs/guide.md#organisation-du-dépôt) et [les tests](docs/guide.md#tests).

Les choix de conception sont dans [`docs/decisions.md`](docs/decisions.md).
