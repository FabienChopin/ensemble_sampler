# Guide d'esmda

Le [README](../README.md) suffit pour installer esmda et faire tourner l'exemple. Ce guide
donne le détail :

- [L'exemple en détail](#lexemple-en-détail) : ce qu'affichent les commandes, comment lire les résultats
- [Faire sa propre inversion](#faire-sa-propre-inversion) : configuration, branchement du code, lancement, reprise
- [Résultats](#résultats) : le dossier de travail, les notations, lire le posterior en Python
- [Pourquoi plusieurs itérations](#pourquoi-plusieurs-itérations) : une itération ou plusieurs, en images
- [Un ensemble trop petit](#un-ensemble-trop-petit) : ce que fausse un petit ensemble, et la localisation
- [Organisation du dépôt](#organisation-du-dépôt) et [tests](#tests)

---

## L'exemple en détail

Le dossier `exemple/` contient une inversion complète qui tourne sur un PC en moins
d'une minute. Un **simulateur jouet**, `exemple/simulateur_jouet.py`, joue le rôle du code de
calcul : un mur de 10 mm dont on impose la température en surface, avec une conductivité k(T)
qui dépend de la température. On cherche deux paramètres :

- `temperature_surface` : la température imposée en surface, fonction du temps ;
- `conductivite` : la conductivité du mur, fonction de la température.

Quatre capteurs mesurent la température : un pyromètre en surface, et des thermocouples à
2,5 mm, à 5 mm et en face arrière. Un capteur meurt dès qu'il dépasse 1000 K : le
pyromètre vers 21 s, le thermocouple à 2,5 mm vers 31 s, celui à 5 mm vers 47 s ; celui de
la face arrière, qui reste sous 1000 K, mesure jusqu'au bout (60 s). Les
mesures sont synthétiques : une « vérité » a été tirée au hasard, simulée, puis bruitée
(`exemple/generer_donnees.py`). Le simulateur est branché par
`exemple/calcul.yaml` (voir [Brancher son code de calcul](#2-brancher-son-code-de-calcul)) : pour essayer l'exemple,
vous n'avez pas à l'ouvrir.

```bash
esmda check   exemple/config.yaml   # vérifie la configuration, ne lance rien
esmda run     exemple/config.yaml   # lance l'inversion complète
esmda results exemple/config.yaml --verite exemple/mesures/parametres_vrais.npz
```

**`esmda check`** affiche un résumé (taille des paramètres, nombre de mesures, nombre
total de simulations) et trace `exemple/esmda_check.png` : des courbes tirées dans le
prior et les mesures. Regardez cette figure avant chaque inversion : le prior doit
être plausible et englober ce que vous attendez.

**`esmda run`** enchaîne les itérations et affiche, pour chaque série de mesures,
l'**écart moyen** entre simulation et mesures, en unités de sigma :

```
=== Itération 4/4 : écart moyen aux mesures ===
    temperature_de_surface       1.03 sigma
    thermocouple_1               1.06 sigma
    thermocouple_2               0.99 sigma
    thermocouple_arriere         1.01 sigma
...
Inversion terminée : 4 itérations, posterior dans exemple/resultats/iteration_4
```

Un écart proche de **1 sigma** veut dire que les simulations collent aux mesures à
l'erreur de mesure près : c'est le but. Très au-dessus de 1, le modèle ou le prior
n'expliquent pas les données ; très en dessous, sigma est probablement surestimé.
esmda n'émet pas d'avertissement : le seuil acceptable dépend trop du cas (nombre de
mesures par série, sigma, erreur de modèle). C'est à vous de juger.

**`esmda results`** montre ce que l'inversion a donné. Comme les mesures de l'exemple
sont synthétiques, on connaît les vrais paramètres (`parametres_vrais.npz`) : l'option
`--verite` les ajoute pour juger le résultat. Sur de vraies mesures, on l'omet.

```
Courbes (temperature_surface, conductivite) : voir la figure resultats_parametres.png

Sorties : écart moyen calcul / mesures, en sigma (≈ 1 : ajusté au bruit près)
  temperature_de_surface   prior    12.44   ->   posterior   1.02
  thermocouple_1           prior    28.36   ->   posterior   1.05
  ...
```

Et deux figures dans `exemple/resultats/` :

- `resultats_parametres.png` : pour chaque paramètre, la bande à 95 % du prior (gris),
  celle du posterior (bleu), sa médiane, et la vérité (tirets) ;
- `resultats_sorties.png` : pour chaque capteur, les sorties du code de calcul
  simulées avec le prior et avec le posterior, et les mesures (rouge).

Les figures sont des fichiers PNG. Pour les voir dans des fenêtres, ajoutez `--afficher` à
`esmda check` ou `esmda results` : elles s'ouvrent réduites à la taille de l'écran, avec la
loupe et le déplacement de matplotlib, et la commande rend la main quand on les ferme. Il
faut un écran graphique (sur un calculateur : `ssh -X`) ; sans écran, `--afficher` le dit et
les PNG sont écrits comme d'habitude. Pour un PNG trop grand pour l'écran :
`display -resize '1600x1000>' figure.png`.

Ici, les deux paramètres sont bien retrouvés : la bande du posterior est bien plus
étroite que celle du prior et suit la vérité. Elle s'élargit là où les mesures manquent :
la température de surface après la mort du pyromètre (21 s), et la conductivité au-dessus
de 1000 K (aucun capteur ne survit au-delà).

La température de surface ne retombe pas pour autant sur le prior après 21 s : la chaleur
imposée en surface atteint les thermocouples par conduction, avec un retard d'autant plus
grand qu'ils sont profonds (de l'ordre de e²/a, a = k/ρc : quelques secondes à 2,5 mm,
une vingtaine à 5 mm, une minute à 10 mm). Les thermocouples renseignent donc sur la
surface un peu plus tôt, et de plus en plus flou avec la profondeur. Largeur de la bande
posterior / largeur de la bande prior :

| t | 10 s | 20 s | 25 s | 30 s | 40 s | 50 s | 55 s | 60 s |
|---|---|---|---|---|---|---|---|---|
| tous les capteurs | 0,04 | 0,02 | 0,07 | 0,13 | 0,24 | 0,20 | 0,41 | 0,85 |
| pyromètre seul | 0,04 | 0,03 | 0,64 | 0,94 | 0,99 | — | — | 0,99 |

Avec le pyromètre seul, la bande rejoint le prior en quelques secondes après sa mort
(longueur de corrélation du prior : 5 s). Avec les thermocouples, elle reste étroite tant
qu'un thermocouple proche vit, puis s'ouvre ; à 60 s, plus aucun capteur ne « voit » la
surface à temps, et l'on retrouve presque le prior. Sur un vrai problème, un paramètre dont
la bande reste aussi large que le prior n'est pas contraint par les mesures : c'est une
information en soi.

**Paramètres scalaires.** Les courbes ne se lisent que sur la figure ; les scalaires ont
en plus un résumé chiffré, prior -> posterior (moyenne ± écart-type [bande à 95 %], en
valeurs physiques), et, avec `--verite`, si la vérité est dans la bande du posterior :

```
Paramètres scalaires : prior -> posterior, moyenne ± écart-type [bande à 95 %]
  a   -0.0737 ± 0.927 [-1.9 ; 1.76]   ->   +0.48 ± 0.0864 [0.312 ; 0.636]
  b   -0.0905 ± 0.898 [-1.7 ; 1.81]   ->   +1.2 ± 0.423 [0.409 ; 1.99]
  c   +0.0325 ± 1.02 [-1.97 ; 1.88]   ->   +2.5 ± 0.307 [1.89 ; 3.15]

Dépendances du posterior : ξ de Chatterjee, ligne -> colonne (0 : indépendants ;
1 : la colonne est une fonction de la ligne)
            (1)    (2)    (3)
  (1) a       —   0.51  -0.02
  (2) b    0.50      —   0.07
  (3) c    0.02   0.05      —
```

De 2 à 6 scalaires, la matrice de dépendance du posterior s'affiche, et une figure
`resultats_correlations.png` montre les nuages de points 2 à 2 (prior gris, posterior
bleu ; le sens de la tendance se lit sur la figure, les valeurs de ξ dans le résumé). Ses
axes sont cadrés sur le posterior, pour que sa forme se voie même quand il est bien plus
étroit que le prior. Pour la même raison, dans `resultats_parametres.png`, chaque scalaire
a deux panneaux sur une ligne : prior et posterior, puis le posterior seul, zoomé.
Dans toutes les figures, un scalaire à loi `lognormale` est tracé sur un axe logarithmique
(l'échelle où esmda le tire) : sinon quelques grandes valeurs écrasent tout le reste.

**Lire ξ** (Chatterjee, 2021) : ξ(a → b) dit à quel point b est déterminé par a, quelle
que soit la forme du lien (droite, courbe, non monotone). Il n'est pas symétrique et n'a
pas de signe. Il est plus sévère qu'une corrélation : pour un nuage gaussien de
corrélation linéaire 0,5 / 0,85 / 0,95 / 0,99, ξ vaut 0,15 / 0,49 / 0,70 / 0,87. Une
valeur de 0,5 est donc déjà un lien fort (ici a et b : les mesures contraignent une
combinaison des deux plutôt que chacun séparément). Avec Ne membres, ξ de paramètres indépendants
fluctue autour de 0 d'environ ± 1,3 / √Ne (± 0,09 pour Ne = 200) : en deçà, ce n'est
que du bruit.

Pour relancer de zéro, supprimez `exemple/resultats/`.


### Changer les paramètres

Rien n'est figé dans le package : les paramètres sont ceux de la section `parametres`
du YAML. L'adaptateur de l'exemple (comme le simulateur jouet) reconnaît les siens par leur nom :

- `temperature_surface` : la température de surface, courbe fonction du temps (sinon,
  une rampe fixe) ;
- `conductivite…` (tout nom qui commence ainsi) : la conductivité k(T) d'une couche du
  mur. N paramètres = N couches d'égale épaisseur, la première en surface ;
- `capacite_thermique` : ρc, un scalaire (sinon, 2·10⁶ J/(m³·K)).

Par exemple, un mur à deux couches de capacité thermique inconnue, la surface étant
connue :

```yaml
parametres:
  conductivite_surface:
    abscisse: temperature
    loi: lognormale
    bande: {reference: references/conductivite.txt, ecart: 1.0}
    noyau: gaussien
    longueur_correlation: 400.0
  conductivite_fond:
    abscisse: temperature
    loi: uniforme
    bande: {entre: [1.0, 5.0]}
    noyau: gaussien
    longueur_correlation: 400.0
  capacite_thermique:
    loi: uniforme
    bande: {entre: [1.0e6, 4.0e6]}
```

Puis refaites des mesures synthétiques pour ces paramètres-là, et lancez l'inversion :

```bash
cd exemple
python generer_donnees.py config.yaml   # nouvelles mesures et nouvelle vérité
esmda run config.yaml                   # supprimez d'abord resultats/ s'il existe
esmda results config.yaml --verite mesures/parametres_vrais.npz
```


---

## Faire sa propre inversion

### 1. Écrire le fichier de configuration

Partez de [`exemple/config.yaml`](../exemple/config.yaml) : chaque clé y est commentée.
Il a quatre sections :

| Section | Contenu |
|---|---|
| `abscisses` | Les abscisses des paramètres en courbe, autant qu'on veut, nom libre (`temps`, `temperature`, `position`…) : `debut`, `fin`, `points`. Facultative s'il n'y a que des scalaires. |
| `parametres` | Une entrée par paramètre, nom libre sans espace : sa `loi` et sa `bande` ; pour une courbe, en plus, son `abscisse`, son `noyau` et sa `longueur_correlation`. Ou, pour un paramètre fixé, sa seule `valeur`. |
| `sorties` | Une entrée par série mesurée, nom libre : le fichier de `mesures` (ou `valeur` pour une mesure scalaire) et `sigma` (écart-type de l'erreur de mesure : un nombre pour toute la série, ou `derniere_colonne`). |
| `esmda` | `membres` (Ne), `iterations` (Na), `graine`, `dossier` de travail. |

Le nom d'une abscisse ne sert qu'à l'affichage : une courbe fonction du temps et une
courbe fonction de la température sont traitées de la même façon.

**La loi** dit comment les valeurs se répartissent dans la **bande** :

| `loi` | La bande contient | Valeurs possibles |
|---|---|---|
| `normale` | 95 % des valeurs | toutes, y compris négatives |
| `lognormale` | 95 % des valeurs | strictement positives (bas de la bande > 0) |
| `uniforme` | 100 % des valeurs : ce sont des bornes | entre les bornes, jamais au-delà |

**La bande** se donne de quatre façons :

```yaml
bande: {entre: [400, 800]}                                              # même bande partout
bande: {reference: references/temperature_surface.txt, pourcent: 10}    # référence ± 10 %   (courbes)
bande: {reference: references/conductivite.txt, ecart: 1.0}             # référence ± 1      (courbes)
bande: {moyenne: 1.0, ecart_type: 0.5}                                  # loi normale seulement
```

La dernière forme reprend directement un prior N(moyenne, écart-type) d'un article : esmda
en déduit la bande à 95 %, moyenne ± 1,96 écart-type. Elle n'est acceptée que pour la loi
`normale`.

Un **scalaire** n'a que `loi` et `bande` (`entre`, ou `moyenne` / `ecart_type`).

**Un paramètre fixé** s'écrit `valeur` à la place de tout le reste : le code le reçoit
dans `parametres.npz` comme s'il était estimé, avec la même valeur pour tous les membres, et
ES-MDA n'y touche pas. Passer un paramètre de fixé à estimé (ou l'inverse) ne change donc
que le YAML, jamais l'adaptateur.

```yaml
densite: {valeur: 7800}                    # scalaire                  -> (Ne,)
mailles: {valeur: [1.0, 2.0, 3.0]}         # tableau sans abscisse     -> (Ne, 3)
h:       {valeur: references/h.txt}        # 1 colonne : tableau sans abscisse ;
                                           # 2 colonnes (abscisse, valeur) : courbe,
                                           # sur les abscisses du fichier -> (Ne, n) + "h.abscisse"
```

Une courbe fixée garde les abscisses de son fichier, sans interpolation : s'il faut la
ramener sur d'autres abscisses, c'est le rôle de l'adaptateur. Il faut au moins un
paramètre estimé.

**Une mesure scalaire** (un seul nombre, sans abscisse) s'écrit `valeur` à la place de
`mesures` : `flux: {valeur: -1.2, sigma: 0.5}`. Le code écrit alors dans `sorties.npz`
une valeur par calcul, `"flux"` de forme `(Ne,)`, sans `"flux.abscisse"`.

**Un sigma par mesure** : si chaque mesure a son propre écart-type (capteur à précision
relative, plusieurs phases d'acquisition…), écrivez-le en 3ᵉ colonne du fichier (abscisse,
valeur, sigma) et déclarez `sigma: derniere_colonne`. Le nombre de colonnes doit
correspondre au YAML : un fichier à 3 colonnes avec `sigma: 2.0`, ou à 2 colonnes avec
`sigma: derniere_colonne`, est refusé.

**Le noyau** règle l'allure des courbes tirées (`gaussien` très lisses, `matern52`,
`matern32`, `exponentiel` en dents de scie) et la **longueur de corrélation** l'échelle
sur laquelle elles varient, dans l'unité de l'abscisse. Ajustez-les en regardant la
figure d'`esmda check`.

En interne, ES-MDA met à jour une variable gaussienne m (centrée réduite, corrélée le long
de l'abscisse) ; la valeur physique en est déduite point par point selon la loi
(« anamorphose gaussienne ») : `lognormale` = exponentielle, `uniforme` = fonction de
répartition normale. Les bornes d'une loi uniforme sont donc toujours respectées.

**Fichiers texte** (mesures et références) : deux colonnes séparées par des espaces
(abscisse, valeur ; plus sigma en 3ᵉ colonne avec `sigma: derniere_colonne`), abscisses strictement croissantes, lignes commençant par `#`
ignorées. Chemins relatifs au YAML.

### 2. Brancher son code de calcul

*Cette partie se fait une fois, par qui installe le code de calcul. Ensuite, un
utilisateur ne touche qu'au YAML de l'inversion.*

`esmda` ne sait pas faire tourner votre code : il exécute, pour chaque ensemble, les
commandes du fichier **`calcul.yaml`**, placé à côté du YAML de l'inversion (ou donné par
`esmda run config.yaml --calcul autre.yaml`). Par exemple, sur un supercalculateur :

```yaml
commandes:
  - ccc_msub -E "--wait" -n $(( 2 * $MEMBRES )) lancer_plusieurs_cas.sh
  - python3 concatener_predictions.py "$DOSSIER"
```

(`-n` : les ressources dont votre code a besoin, ici 2 cœurs par membre.)
`ccc_msub` ne transmet pas d'arguments au script : `lancer_plusieurs_cas.sh` lit
`$DOSSIER` dans son environnement, que le job hérite de la commande de soumission.

Les commandes sont exécutées dans l'ordre, par `bash`, depuis le dossier de
`calcul.yaml`. Elles disposent de ces variables :

| Variable | Contenu |
|---|---|
| `$DOSSIER` | dossier de l'itération (`resultats/iteration_k`) |
| `$ITERATION` | numéro de l'itération (0 = prior, …, Na = posterior) |
| `$MEMBRES` | nombre de calculs par itération (Ne) |
| `$ITERATIONS` | nombre d'itérations ES-MDA (Na) |

`python3` y désigne l'interpréteur qui exécute `esmda`.

Entre `esmda` et votre code, il n'y a que **deux fichiers par itération**, dont le contenu
est désigné par les **noms du YAML**. Aucun ordre, aucun indice à respecter :

| Fichier | Écrit par | Contenu |
|---|---|---|
| `$DOSSIER/parametres.npz` | `esmda` | `"nom"` : valeurs de chaque paramètre, une ligne par calcul (`(Ne,)` pour un scalaire, `(Ne, n)` pour une courbe) ; `"nom.abscisse"` : l'abscisse d'une courbe |
| `$DOSSIER/sorties.npz` | vos commandes | `"nom"` : la courbe calculée pour chaque série de `sorties`, `(Ne, n)` ; `"nom.abscisse"` : les n abscisses (croissantes) où votre code l'a calculée. Pour une mesure scalaire (`valeur`) : `"nom"` de forme `(Ne,)`, sans abscisse |

En Python :

```python
p = np.load(f"{dossier}/parametres.npz")
p["conductivite"][i], p["conductivite.abscisse"]      # cas i
...
np.savez(f"{dossier}/sorties.npz", **{"thermocouple_1": T1, "thermocouple_1.abscisse": t, ...})
```

Tout le reste regarde votre code, et lui seul : comment il reçoit ses paramètres
(placeholders dans un fichier de données…), positions des capteurs, pas de temps. Chaque
série peut être calculée sur ses propres abscisses : `esmda` l'interpole aux abscisses de
mesure, qui doivent être couvertes. Des entrées en trop dans `sorties.npz` sont ignorées.

Les commandes ne rendent la main qu'une fois `sorties.npz` écrit, avec un code de retour 0.
Si `sorties.npz` existe déjà, elles ne sont pas relancées. Un fichier invalide (nom
manquant, mauvaise forme, NaN, fichier coupé) est renommé `sorties.invalide.npz`, avec un
message qui dit quoi corriger ; relancer `esmda run` refait alors les calculs.

Dans l'exemple, [`exemple/calcul.yaml`](../exemple/calcul.yaml) n'a qu'une commande :
`simulateur_jouet.py` lit `parametres.npz`, calcule tous les membres d'un coup et écrit
`sorties.npz`. Un vrai code, lui, calcule le plus souvent un cas à la fois à partir d'un jeu
de données texte. Pour celui-là, partez de [`exemple/adaptateur/`](../exemple/adaptateur/),
un adaptateur complet autour d'un faux code de ce genre
([`exemple/code_jouet/thermo1d`](../exemple/code_jouet/thermo1d), même calcul que le
simulateur, mêmes résultats au bit près) ; les commandes à mettre dans `calcul.yaml` sont en
commentaire à la fin de celui de l'exemple :

| Étape, pour chaque membre | Fichier |
|---|---|
| créer `$DOSSIER/membres/membre_0042/`, lancer, vérifier la fin | `adaptateur/calculer_membre.sh` |
| écrire le jeu de données du membre 42 depuis `parametres.npz` | `adaptateur/preparer_membre.py`, `adaptateur/modele.dat` (placeholders `@NOM@`) |
| calculer, écrire `sondes.csv` et le journal | `code_jouet/thermo1d` |
| **puis une fois** : rassembler tous les `sondes.csv` dans `sorties.npz` | `adaptateur/concatener.py` |

Ces commandes lancent les membres en parallèle (`xargs -P`, autant que de cœurs ; sur un
supercalculateur, la soumission de travaux en tient lieu). Un membre est fini quand son
journal se termine par « FIN NORMALE DU CALCUL » : relancé après une coupure, `esmda run`
ne refait que les membres non finis. Les dossiers de membres d'une itération sont effacés
au début de la suivante, une fois ses sorties validées par `esmda` : seuls ceux de la
dernière restent. Un calcul par membre est bien plus lent que le simulateur : c'est un
modèle à copier, pas la façon de lancer l'exemple.

**Pour un code qui lit un fichier netCDF3** et un fichier texte de conditions aux
limites, partez de [`exemple_cdl/`](../exemple_cdl/), un second exemple complet
(`esmda run exemple_cdl/config.yaml`, une demi-minute) autour du faux code
`code_jouet/conduction1d`. Son `adaptateur/preparer_membre.py` écrit, pour chaque membre :

- `membre.cdl`, à partir du CDL d'un cas normal (`ncdump cas.nc > default.cdl`) : chaque
  paramètre du YAML remplace la variable du même nom, le reste est recopié. Un scalaire
  va dans un scalaire ; une courbe dans un tableau, son abscisse dans l'autre variable de
  la même dimension, dont la taille suit la courbe ; un tableau sans abscisse, seulement
  dans une variable seule sur sa dimension. Puis `ncgen -k nc3 -o membre.nc
  membre.cdl`.
- `source_term.txt`, écrit de zéro : les temps en ligne 1, puis une ligne par temps et une
  colonne par nom de `SOURCE_COLUMNS` (température imposée, flux, coefficient d'échange),
  séparés par des virgules. Il en faut au moins une ; les autres valent 0 (les
  combinaisons ne sont pas vérifiées : c'est le code qui décide). Les colonnes données doivent avoir les mêmes temps, sinon le script
  s'arrête : rien n'est interpolé, une colonne fixée (`h.txt`) s'écrit donc aux temps des
  colonnes estimées. Ces temps vont aussi dans la variable `time_table` du CDL.

Ajouter ou retirer une variable du CDL : rien à changer dans l'adaptateur, seulement le
YAML. Une colonne du fichier texte : deux lignes en tête du script. Ce qui n'est pas estimé
est fixé dans le YAML (`valeur`). Le code écrit un champ de température ; `collecter.py`
l'interpole aux positions des thermocouples (`SONDES`). Voir l'en-tête de chaque script.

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
  empreinte.txt        empreinte de la configuration (reprise refusée si elle a changé)
  iteration_0/         prior
    m.npy              paramètres m (Ne, Nm), gaussiens : ce que met à jour ES-MDA
    parametres.npz     valeurs physiques, par nom : ce que lit le code
    sorties.npz        sorties du code, par nom de série
    d.npy              données prédites d = g(m) aux abscisses de mesure (Ne, Nd) ;
                       écrit en dernier : sa présence marque l'itération comme finie
  iteration_1/ …
  iteration_Na/        posterior
    membres/           (exemple) dossiers de calcul des membres, gardés pour la dernière
                       itération seulement : les précédents sont effacés une fois validés
  resultats_parametres.png, resultats_sorties.png    figures d'`esmda results`
  resultats_correlations.png                         nuages de points 2 à 2 (2 à 6 scalaires)
```

### Notations

Ce sont celles d'Emerick & Reynolds (2013), l'article d'origine d'ES-MDA, reprises par la
littérature qui a suivi :

| Notation | Sens | Ici |
|---|---|---|
| m | paramètres d'un membre (vecteur de taille Nm), gaussiens | `m.npy`, une ligne par membre ; valeurs physiques dans `parametres.npz` |
| g(m) | modèle direct : le code de calcul, suivi de l'interpolation aux abscisses de mesure | `calcul.yaml` |
| d | données prédites, d = g(m) (vecteur de taille Nd) | `d.npy` |
| d_obs | données observées | fichiers `mesures` (ou `valeur`) de la section `sorties` |
| C_D | covariance de l'erreur de mesure (ici diagonale : sigma²) | `sigma` de chaque série |
| α | facteur d'inflation de C_D, avec Σ 1/α = 1 | α = Na à chaque itération |
| Ne, Na | taille de l'ensemble, nombre d'itérations | `membres`, `iterations` |

Mise à jour d'un membre : m^a = m^f + C_MD (C_DD + α C_D)⁻¹ (d_uc − d^f), avec
d_uc ~ N(d_obs, α C_D), et C_MD, C_DD les covariances estimées sur l'ensemble.

Lire le posterior en Python (exemple avec la configuration fournie) :

```python
import numpy as np

p = np.load("exemple/resultats/iteration_4/parametres.npz")   # iteration_Na = posterior

for nom in p:
    if nom.endswith(".abscisse"):
        continue
    bas, haut = np.percentile(p[nom], [2.5, 97.5], axis=0)      # bande à 95 %
    print(f"{nom:20s} moyenne entre {p[nom].mean(0).min():.4g} et {p[nom].mean(0).max():.4g}")
```


---

## Pourquoi plusieurs itérations

ES-MDA suppose, à chaque itération, que la sortie du code varie **comme une droite** avec
les paramètres : il ajuste cette droite sur l'ensemble des membres, et s'en sert pour
déplacer chaque membre vers la mesure. Si le code n'est pas linéaire, une seule itération
(Na = 1) ajuste la droite sur tout le prior, loin de la solution, et vise à côté. Avec Na
itérations, ES-MDA fait Na petits pas (bruit de mesure gonflé d'un facteur Na à chacun) et
réajuste la droite à chaque pas, de plus en plus près de la solution.

Pour le voir, un seul paramètre m, un modèle courbe d = m + 0,3 m³ et une mesure : le
posterior exact se calcule, on peut juger. Chaque colonne est un pas ; de haut en bas : les
membres avant le pas et la droite qu'ES-MDA ajuste sur eux (c'est tout ce qu'il « voit » du
modèle), le trajet de quelques membres, la répartition de m avant et après.

![Un modèle courbe : une itération ou quatre petits pas](figures/iterations_scalaire.png)

- En orange, Na = 1 : la droite du prior s'écarte de la courbe là où est la mesure ; les
  membres font un grand saut, et atterrissent trop à gauche et trop étalés.
- En bleu, Na = 4 : chaque droite est ajustée sur les membres du moment, de plus en plus
  près de la mesure ; les sauts raccourcissent, et la répartition finale colle au posterior
  exact.

![Ce qu'on obtient sur m](figures/iterations_bilan.png)

Une itération donne 1,06 ± 0,42 ; quatre, 1,37 ± 0,24 ; seize, 1,40 ± 0,21 ; l'exact est
1,41 ± 0,19. Au-delà de quelques itérations, le gain est faible.

Sur l'exemple (mur chauffé), le code est peu non linéaire : avec une itération, les calculs
du posterior restent à 2 à 3 σ des thermocouples ; avec quatre, ils tombent à 1 σ, au bruit
de mesure près.

![L'exemple : une itération ou quatre](figures/iterations_exemple.png)

### Ce que les itérations ne rattrapent pas

Plusieurs itérations corrigent l'effet d'un modèle courbe, mais **monotone** : à une mesure
correspond une seule valeur du paramètre. Avec d = m², les valeurs m = +1,5 et m = −1,5
expliquent la mesure aussi bien : le posterior exact a deux bosses. Sur le prior, symétrique,
d monte autant à gauche qu'à droite : la droite ajustée est plate. ES-MDA ne voit aucun lien
entre m et d, et ne bouge pas, quel que soit le nombre d'itérations : à la fin, l'ensemble
est toujours le prior, à 6 σ de la mesure.

![Un cas hors de portée d'ES-MDA](figures/iterations_impossible.png)

Ce qui alerte ici : l'écart aux mesures affiché à chaque itération ne baisse pas. Avec un
prior un peu décalé, ES-MDA suit surtout l'une des deux bosses et sous-estime l'autre :
le posterior obtenu n'est pas le bon, même si une partie des membres s'ajuste à la mesure.

Figures refaites par `python docs/demo_iterations.py` (~15 s).

## Un ensemble trop petit

ES-MDA ajuste ses droites sur les membres : avec peu de membres, le hasard du tirage y fait
apparaître des liens qui n'existent pas, entre un paramètre et une mesure qu'il n'influence
en rien. ES-MDA fait alors bouger ce paramètre, et le resserre comme s'il était mesuré.

Pour le voir, 60 paramètres, dont 10 mesurés directement et 50 **sans aucun effet** sur les
mesures : la réponse exacte, pour ces 50, est leur prior (moyenne 0, écart-type 1).

![Un petit ensemble : des paramètres inutiles déplacés et resserrés](figures/limites_petit_ensemble.png)

- (a) Dans le prior, 30 membres suffisent à faire apparaître une corrélation (+0,14) entre
  une mesure et un paramètre inutile ; avec 1000 membres, elle disparaît (0,00).
- (b) Après 4 itérations à 30 membres, les 50 paramètres inutiles ont un écart-type moyen de
  0,72 au lieu de 1 (0,52 pour le plus resserré), et une moyenne déplacée jusqu'à 1,87.
  À 1000 membres : 0,99, et 0,26 au plus.
- (c) Le pire d'entre eux : à 30 membres, ES-MDA en est « sûr », à tort.

Ce qui alerte : un paramètre que rien ne devrait renseigner sort resserré du posterior. Le
remède le plus simple est d'augmenter `membres`.

### La localisation, un remède qu'esmda n'a pas

Quand on sait d'avance quelles mesures peuvent agir sur quels paramètres, on peut interdire
les autres liens : c'est la **localisation**. Exemple : une température de surface T_s(t),
vue par un thermocouple qui ne voit que le passé de T_s et meurt à 30 s. Une mesure ne peut
donc renseigner T_s qu'avant son propre instant ; après 40 s, rien ne la renseigne, et la
réponse exacte y est le prior.

![La localisation par la causalité](figures/limites_localisation.png)

En haut, la bande grise est la réponse exacte ; en bas, en bleu, les liens autorisés entre
chaque mesure et chaque instant de T_s.

- 1000 membres, sans localisation : juste (après 40 s, écart-type 0,97 fois celui du prior,
  pour 1 exact).
- 30 membres, sans localisation : après 40 s, ES-MDA resserre T_s à 0,58 fois le prior,
  sans aucune mesure pour le justifier.
- 30 membres, causalité stricte (une mesure ne touche que le passé) : après 40 s, de nouveau
  juste (1,06) ; mais entre 30 et 40 s, trop large (0,97 pour 0,71 exact), car les mesures
  des dernières secondes renseignent aussi un peu au-delà, par la corrélation du prior.
- 30 membres, causalité avec une marge qui décroît en douceur : 0,81 entre 30 et 40 s, plus
  près de l'exact.

esmda ne fait pas de localisation : ces figures montrent la limite et la piste ; avec
esmda, le remède reste un ensemble assez grand.

Figures refaites par `python docs/demo_limites.py` (quelques secondes).

---

## Organisation du dépôt

| Chemin | Rôle |
|---|---|
| `esmda/cli.py` | commandes `esmda check`, `esmda run` et `esmda results` |
| `esmda/config.py` | lecture et validation du YAML (messages d'erreur en français) |
| `esmda/prior.py` | tirage du prior : scalaires et courbes, lois normale / log-normale / uniforme, noyaux de covariance |
| `esmda/data.py` | lecture des mesures, construction des données prédites d à partir de sorties.npz |
| `esmda/core.py` | mise à jour ES-MDA (résout le plus petit des systèmes Nd × Nd ou Ne × Ne) |
| `esmda/workflow.py` | enchaînement des itérations, reprise, contrôles de sécurité |
| `esmda/report.py` | résumés et figures d'`esmda check` et d'`esmda results` |
| `exemple/config.yaml` | configuration commentée de l'exemple |
| `exemple/calcul.yaml` | lancement du code de calcul de l'exemple : un calcul par membre, en parallèle |
| `exemple/code_jouet/thermo1d` | faux code de calcul, un membre à la fois : un jeu de données texte -> `sondes.csv` |
| `exemple/adaptateur/` | entre esmda et thermo1d : jeu de données par membre, lancement, concaténation ; modèle à copier pour brancher son code |
| `exemple_cdl/` | second exemple complet, pour un code qui lit un CDL (netCDF3) et `source_term.txt` : faux code `code_jouet/conduction1d`, adaptateur (`default.cdl`, `preparer_membre.py`, `collecter.py`), mesures synthétiques (`generer_donnees.py`) |
| `exemple/simulateur_jouet.py` | le code de calcul de l'exemple (conduction 1D), vectorisé sur tous les membres ; sert aussi à `generer_donnees.py` |
| `exemple/generer_donnees.py` | fabrique des mesures synthétiques et la vérité pour n'importe quel YAML |
| `exemple/mesures/`, `exemple/references/` | mesures synthétiques, vrais paramètres, courbes de référence du prior |
| `tests/` | tests (`pytest`) ; `tests/test_core.py` vérifie la formule de mise à jour, `tests/test_non_regression.py` compare l'exemple à `tests/reference/exemple.npz` |
| `README.md`, `docs/guide.md` | prise en main ; guide détaillé (ce document) |
| `docs/demo_iterations.py` | figures « Pourquoi plusieurs itérations », dont un cas hors de portée (`docs/figures/iterations_*.png`) |
| `docs/demo_limites.py` | figures « Un ensemble trop petit » (`docs/figures/limites_*.png`) |
| `docs/decisions.md` | choix de conception, questions ouvertes et pistes pour plus tard |
| `CLAUDE.md`, `.claude/` | consignes, skills (`/decision`, `/brancher-code`, `/verifier`) et rôles pour Claude Code |

## Tests

```bash
pytest          # une quinzaine de secondes, sur tous les cœurs (pytest-xdist)
pytest -n 0     # un seul processus (plus lisible pour déboguer)
pytest --cov    # couverture : quelles lignes aucun test n'exécute (un guide, pas un objectif)
ruff check      # style : PEP 8, PEP 257, guide Google (réglages dans pyproject.toml)
```

Le code, ses docstrings et ses commentaires sont en anglais ; tout ce que lit l'utilisateur
(messages, clés YAML, options, documentation) reste en français.

Les tests tournent aussi sur GitHub à chaque push (`.github/workflows/tests.yml`). Audit
occasionnel de leur efficacité par mutation (petits bugs injectés un à un, chacun doit faire
échouer un test) : `python tests/mutation.py .`, une vingtaine de minutes.

**Non-régression de bout en bout** (`tests/test_non_regression.py`) : l'exemple complet
(1000 membres, 4 itérations) est relancé et comparé à une référence enregistrée,
`tests/reference/exemple.npz` : écart aux mesures de chaque série à chaque itération,
médiane et bande à 95 % du posterior de chaque paramètre, moyenne et écart-type des
données prédites. Si un changement modifie les résultats volontairement, régénérez la
référence (`python tests/test_non_regression.py`) et committez-la avec le changement.

**Cœur ES-MDA** (`tests/test_core.py`) : `esmda_update` doit donner, aux arrondis près, la
mise à jour d'Emerick & Reynolds (2013, *Computers & Geosciences* 55, 3-15),
m + C_MD (C_DD + α C_D)⁻¹ (d_uc − d), dans ses deux écritures (système Nd × Nd ou Ne × Ne).
Les tests vérifient le code, pas les propriétés de la méthode.
