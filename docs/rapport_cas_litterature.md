# Cas de la littérature passés dans esmda : rapport d'incidents

Branche `cas-litterature`, à partir de `simplification`. Chaque cas est monté comme le
ferait un utilisateur (README + exemple), dans `cas_litterature/<cas>/`. Les énoncés
viennent du code source public des exemples (dépôts clonés), pas de mémoire. Les
bibliothèques de comparaison (dageo, iterative_ensemble_smoother) sont installées dans un
environnement à part, jamais dans celui d'esmda.

Gravité : **bloquant** (impossible sans contourner le package), **bug** (résultat ou
affichage faux), **friction** (on y arrive, mais en devinant ou en bricolant),
**détail**. Statut : *proposé* (rien fait), *corrigé* (changement minime fait sur la
branche, commit indiqué).

## Bilan

**7 cas, 7 sources publiques** (code lu dans les dépôts clonés), chacun comparé à une
référence calculée (posterior exact quand il existe, sinon échantillonnage d'importance)
et, quand c'était possible, à l'implémentation d'origine (dageo, iterative_ensemble_smoother).

**Le calcul est juste** : aucun résultat faux imputable à esmda. Dans chaque cas, esmda se
comporte comme dageo et ies (mêmes moyennes, mêmes écarts-types, mêmes biais connus
d'ES-MDA en non linéaire ou à petit ensemble). La loi `uniforme` d'esmda est exactement
l'anamorphose utilisée par l'exemple ies de l'oscillateur, et évite l'empilement aux
bornes que provoque l'écrêtage de dageo.

**Ce qui coince est l'expressivité et l'usage**, pas l'algorithme : 20 incidents, dont 4
bloquants.

### Propositions, par priorité

| Priorité | Proposition | Incidents | Effort estimé | Change les résultats de l'exemple ? |
|---|---|---|---|---|
| 1 | ✅ Fait : avertir en fin de run si le posterior est loin des mesures (> 2 σ) ; rien pour ≪ 1 σ (décidé) | 20 | quelques lignes | non |
| 2 | Sigma par mesure : 3ᵉ colonne optionnelle du fichier de mesures (et/ou sigma en %) | 9, 12 | petit (config + data) | non |
| 3 | Mise à jour dans l'espace des données quand Nd < Ne | 1 | ~10 lignes dans `core.py` | arrondis seulement (à vérifier, tolérance 1e-6) |
| 4 | α décroissants optionnels (`alphas: [...]`, normalisés) | 13, 20 | petit (config + workflow) | non (option) |
| 5 | Mesures et sorties scalaires ou « aux points » (sans abscisse ni interpolation) | 3, 5, 11, 16 | moyen (format + figures) | non |
| 6 | Résumé chiffré dans `esmda results` (moyenne, écart-type, quantiles ; corrélations des scalaires) | 4, 10 | petit | non |
| 7 | Champs 2D (abscisse 2D, noyau anisotrope) | 17 | moyen à gros | non |
| 8 | Prior en moyenne / écart-type ; noyau `independant` | 2, 7, 19 | petit | non |
| 9 | Variable `$CONFIG` pour les commandes ; ne plus forcer `python3` | 6, 18 | petit | non |
| 10 | Figures : grand nombre de séries, petites valeurs, sorties à un point | 5, 14, 15 | petit | non |

Corrigé en cours de route (changement minime) : incident 8 (libellés). Corrigés ensuite : incident 20 (avertissement de non-convergence), incident 7 (bande à ±1,96σ), incident 15 (graduations), incident 14 (légende).

## Synthèse

| # | Cas | Gravité | Résumé | Statut |
|---|---|---|---|---|
| 1 | Evensen | bloquant | Coût en Ne² : grands ensembles impossibles, 13 s par mise à jour à Ne = 10 000 pour 1 donnée | proposé |
| 2 | Evensen | friction | Prior donné par moyenne / écart-type dans la littérature, esmda exige une bande | proposé |
| 3 | Evensen | friction | Mesure ou sortie scalaire : il faut inventer une abscisse | proposé |
| 4 | Evensen | friction | `esmda results` n'affiche ni moyenne ni écart-type du posterior | proposé |
| 5 | Evensen | bug | Figure des sorties illisible pour une sortie à un point | proposé |
| 6 | Evensen | friction | Deux variantes d'un cas : `calcul.yaml` ne sait pas quelle configuration tourne | proposé |
| 7 | Evensen | détail | « 95 % » : la bande ±2σ contient en fait 95,45 % | corrigé (±1,96σ) |
| 8 | Evensen | détail | Légende « post calculé », pluriels « 1 valeurs », « 1 mesures » | corrigé |
| 9 | Polynôme | bloquant (≥ quelques dizaines de mesures) | Un seul sigma par série : une série et une sortie dupliquée par mesure (voir 12) | proposé |
| 10 | Polynôme | friction | Pas de vue des corrélations entre paramètres | proposé |
| 11 | Polynôme | détail | « abscisses de 0 à 0 » pour une série d'un point | proposé |
| 12 | Oscillateur | bloquant | Conséquence de 9 avec 50 mesures : YAML généré, 101 Mo de sorties par itération, 50 lignes par itération à l'écran | proposé |
| 13 | Oscillateur, Theis | friction | α constant seulement : les schémas décroissants des exemples sont impossibles (voir aussi 20) | proposé |
| 14 | Oscillateur | détail | Figure de `check` : légende de 50 entrées qui déborde, avertissement matplotlib affiché | clos : corrigé (légende ≤ 10 séries) |
| 15 | Oscillateur | détail | Graduations illisibles pour de petites valeurs (λ ~ 3e-4) | clos : corrigé (scilimits (−3, 3)) |
| 16 | Geertsma | friction | Mesures sur une grille 2D : abscisse inventée (numéro du point), interpolation et figure sans sens | proposé |
| 17 | Réservoir 2D | bloquant | Pas de champ 2D : le contournement 1D donne un prior en bandes, géologiquement faux | proposé |
| 18 | Réservoir 2D | friction | `python3` des commandes = l'interpréteur d'esmda, pas celui de l'environnement du code | proposé |
| 19 | Régression | friction | Vecteur de paramètres indépendants : 25 entrées, ou une « courbe » à longueur de corrélation quasi nulle (astuce non documentée) | proposé |
| 20 | Theis | bug (silencieux) | Non-convergence non signalée : posterior à 8,7 σ des mesures, « Inversion terminée » sans avertissement | clos : corrigé (avertissement > 2 σ) |

---

## Cas 1 : Evensen (IPAM 2017), un scalaire, modèle linéaire puis non linéaire

**Source** : exemple `examples/basicESMDA.py` de dageo (ex-resmda, github.com/tuda-geo/dageo),
qui reproduit les pages 34 et 38 de l'exposé de G. Evensen à l'IPAM (mai 2017).
Énoncé copié du code : prior x ~ N(1, 1) ; modèle y = x(1 + βx²), β = 0 puis 0,2 ;
une donnée y_obs = g(−1), non bruitée ; σ = 1 ; `alphas=10` (α = 10, dix fois) ;
Ne = 10⁷ dans l'exemple.

**Montage** : `cas_litterature/evensen_scalaire/` : un adaptateur `modele.py` (12 lignes),
deux dossiers `lineaire/` et `non_lineaire/` (config.yaml, calcul.yaml, mesure.txt),
`comparer.py` (posterior exact par la règle de Bayes intégrée sur une grille, et dageo
sur le même problème).

**Résultats** (Ne = 2000, graine 1 ; comparer.py) :

| | moyenne | écart-type |
|---|---|---|
| linéaire, exact | +0,0000 | 0,7071 |
| linéaire, esmda | −0,0059 | 0,7085 |
| linéaire, dageo | −0,0390 | 0,7135 |
| non linéaire, exact | −0,1502 | 0,6029 |
| non linéaire, esmda | −0,1831 | 0,5858 |
| non linéaire, dageo | −0,2128 | 0,5863 |

Sur 4 graines (1 à 4), esmda donne en linéaire une moyenne entre −0,055 et +0,023 et un
écart-type entre 0,698 et 0,715 ; en non linéaire, une moyenne entre −0,227 et −0,153 et
un écart-type entre 0,579 et 0,592. Le cas linéaire est retrouvé aux fluctuations
d'échantillonnage près. En non linéaire, esmda et dageo sous-estiment tous deux un peu
l'écart-type (≈ 0,59 contre 0,603) : c'est l'approximation d'ES-MDA hors du cadre
linéaire-gaussien, pas un défaut d'esmda. **Pas de bug de calcul.**

### Incident 1 — Coût en Ne² : grands ensembles impossibles (bloquant)

- **Ce que je faisais** : reprendre Ne = 10⁷, la valeur de l'exemple de référence.
- **Ce qui s'est passé** : impossible. `esmda_update` résout un système Ne × Ne
  (formulation dans l'espace des membres), quel que soit le nombre de données Nd.
  Mesuré (`esmda_update`, Nd = 1) :

  | Ne | une mise à jour | matrice Ne × Ne |
  |---|---|---|
  | 1 000 | 0,05 s | 8 Mo |
  | 2 000 | 0,19 s | 32 Mo |
  | 5 000 | 2,59 s | 200 Mo |
  | 10 000 | 13,2 s | 800 Mo |
  | 10⁷ | — | 800 To |

  Le run complet à Ne = 2000 a pris 5 s (37 s de CPU) pour **une seule donnée**. dageo
  résout un système Nd × Nd (ici 1 × 1).
- **Cause** : choix de la formulation Ne × Ne, fait pour Nd ≫ Ne (l'exemple thermique :
  798 données). Déjà noté dans le comparatif avec iterative_ensemble_smoother (ies plus
  rapide quand Ne > Nd).
- **Solution proposée** : choisir la formulation selon la taille : si Nd < Ne, résoudre
  (C_DD + α C_D) en Nd × Nd (formule d'Emerick & Reynolds telle quelle) ; sinon garder
  Ne × Ne. Les deux sont mathématiquement identiques (déjà vérifié par
  `test_ensemble_space_formula_equals_kalman_gain_formula`). Une dizaine de lignes dans
  `core.py`. Ne change pas la référence de non-régression au-delà des arrondis (Nd = 798
  < Ne = 1000 : l'exemple basculerait ; à vérifier avec le test, tolérance 1e-6).
- **Statut** : proposé (touche le cœur : pas un changement minime).

### Incident 2 — Prior « moyenne / écart-type » contre « bande » (friction)

- **Ce que je faisais** : écrire le prior x ~ N(1, 1) de l'article.
- **Ce qui s'est passé** : la loi `normale` ne se décrit que par une bande à 95 % ; il faut
  convertir de tête : `bande: {entre: [-1, 3]}` (1 ± 2σ). La littérature donne
  presque toujours moyenne et écart-type ; la conversion est une source d'erreur (oublier
  le facteur 2, ou utiliser 1,96).
- **Solution proposée** : accepter aussi `bande: {moyenne: 1, ecart_type: 1}` pour
  `normale` (et `{mediane, facteur}` ou moyenne/écart-type du log pour `lognormale`).
  `esmda check` afficherait les deux formes.
- **Statut** : proposé (change le format du YAML).

### Incident 3 — Mesure ou sortie scalaire : abscisse obligatoire (friction)

- **Ce que je faisais** : déclarer une donnée unique, y_obs = −1.
- **Ce qui s'est passé** : une série mesurée est forcément un fichier à 2 colonnes ; j'ai
  écrit `mesure.txt` = `0.0 -1.0` avec une abscisse inventée (0). Côté code, `sorties.npz`
  doit contenir `y` de forme (Ne, 1) **et** `y.abscisse = [0.0]`. Un tableau `y` de forme
  (Ne,) est refusé. Pour les paramètres, au contraire, un scalaire n'a pas d'abscisse :
  l'asymétrie surprend.
- **Solution proposée** : dans le YAML, `sorties: y: {valeur: -1.0, sigma: 1.0}` pour une
  donnée scalaire ; dans `sorties.npz`, accepter `y` de forme (Ne,) sans abscisse, comme
  pour les paramètres.
- **Statut** : proposé (format).

### Incident 4 — `esmda results` sans moyenne ni écart-type (friction)

- **Ce que je faisais** : comparer le posterior à la valeur de l'article.
- **Ce qui s'est passé** : `esmda results` affiche seulement « largeur 69.4 % » (bande
  posterior / prior) et l'écart aux mesures. Pour obtenir moyenne et écart-type, il a
  fallu ouvrir `iteration_10/parametres.npz` en Python (dans `comparer.py`).
- **Solution proposée** : pour un scalaire, afficher prior → posterior : moyenne,
  écart-type, médiane et bande à 95 %. Pour une courbe, la même chose en min/max sur
  l'abscisse, ou écrire un `resume.txt`.
- **Statut** : proposé.

### Incident 5 — Figure des sorties illisible pour une sortie à un point (bug d'affichage)

- **Ce qui s'est passé** : `resultats_sorties.png` trace des bandes `fill_between` sur une
  abscisse d'un seul point : un trait vertical, axe des x de −0,04 à 0,04, rien de
  lisible. La figure des paramètres (histogrammes prior / posterior) est, elle, correcte.
- **Solution proposée** : pour une série d'un seul point, tracer les histogrammes des
  sorties calculées prior / posterior et la mesure ±2σ, comme pour un paramètre scalaire.
- **Statut** : proposé.

### Incident 6 — Deux variantes d'un même cas (friction)

- **Ce que je faisais** : faire tourner β = 0 et β = 0,2 depuis un même dossier.
- **Ce qui s'est passé** : `calcul.yaml` est lu à côté du YAML, et ses commandes ne savent
  pas quelle configuration tourne (aucune variable ne la donne). Pour passer β au modèle,
  il a fallu deux dossiers, chacun avec sa copie de `config.yaml`, `calcul.yaml` et
  `mesure.txt`. `--calcul` existe mais doit être retapé à chaque `esmda run`.
- **Solution proposée** : exporter `$CONFIG` (chemin de la copie `config.yaml` du dossier
  de travail) dans l'environnement des commandes : l'adaptateur peut y lire ce qu'il veut
  (une section libre réservée au code, par exemple `code: {beta: 0.2}`, ignorée par
  esmda). À discuter : c'est une entorse légère à « le YAML ne parle pas du code ».
- **Statut** : proposé.

### Incident 7 — « 95 % » vaut 95,45 % (détail)

- **Ce qui s'est passé** : README et `prior.py` disent que la bande contient 95 % des
  valeurs ; la conversion utilise ±2σ, soit 95,45 %. `test_prior.py` teste d'ailleurs
  0,954. Sans effet pratique, mais faux à la lettre, et visible dès qu'on compare à un
  prior de la littérature donné en moyenne / écart-type.
- **Solution proposée** : écrire « ±2 écarts-types (≈ 95 %) » partout, ou passer à 1,96σ
  (changerait la référence de non-régression : non).
- **Statut** : **corrigé** (décision de l'utilisateur du 2026-12-09, branche
  `correction-suite-benchmark-litterature`) : σ = demi-largeur de la bande / 1,96, la bande
  contient exactement 95 %. Les résultats de l'exemple changent : référence de
  non-régression régénérée. Les bandes `normale` des cas de la littérature sont réécrites
  en μ ± 1,96σ pour garder exactement le prior N(μ, σ) des articles : les chiffres de ce
  rapport restent valables.

### Incident 8 — Libellés (détail)

- `esmda results`, légende de la figure des sorties : « post calculé (95 %) » au lieu de
  « posterior calculé » (le libellé reprend la clé interne `post`).
- `esmda check` : « Total : 1 valeurs par membre », « 1 mesures ».
- **Statut** : corrigé (`esmda/report.py` : légende « posterior calculé », accord des pluriels).

---

## Cas 2 : polynôme à priors gaussiens (iterative_ensemble_smoother)

**Source** : `docs/source/Polynomial.py` d'iterative_ensemble_smoother 1.3.0
(github.com/equinor/iterative_ensemble_smoother). Énoncé copié du code : a, b, c ~ N(0, 1)
indépendants ; y = a x² + b x + c, évalué en x = 0…8 ; mesures en x = 0, 2, 4, 6, 8,
valeur = N(1 ; 0,1) × y_vrai(x) (graine 12345), écart-type de chaque mesure = 0,1 × y_vrai(x) ;
vérité a = 0,5, b = 1, c = 3 ; Ne = 200 ; `ESMDA(...)` avec `alpha` par défaut = 5 (vérifié
dans le code d'ies : 5 itérations à α = 5) ; `truncation=1.0`.

**Montage** : `cas_litterature/polynome/` : `generer_mesures.py` (mêmes tirages que l'exemple),
`modele.py` (adaptateur, 15 lignes), `config.yaml`, `calcul.yaml`, `comparer.py`
(posterior exact par les formules de Kalman, problème gauss-linéaire ; et le code de
l'exemple ies, mêmes graines).

**Résultats** (moyenne ± écart-type du posterior) :

| | a | b | c |
|---|---|---|---|
| exact | +0,4316 ± 0,0906 | +1,4220 ± 0,4435 | +2,4578 ± 0,2832 |
| esmda, graine 1 | +0,4796 ± 0,0864 | +1,2015 ± 0,4227 | +2,5001 ± 0,3073 |
| esmda, graines 2 à 5 | +0,428 à +0,445 | +1,367 à +1,451 | +2,427 à +2,483 |
| ies (code de l'exemple) | +0,4162 ± 0,0970 | +1,4708 ± 0,4556 | +2,4239 ± 0,2808 |

esmda et ies s'écartent de l'exact de la même façon, ce qu'on attend de 200 membres. **Pas
de bug de calcul.**

### Incident 9 — Un seul sigma par série (friction ; bloquant dès quelques dizaines de mesures, voir incident 12)

- **Ce que je faisais** : déclarer 5 mesures d'une même courbe, chacune avec son écart-type
  (0,3 ; 0,7 ; 1,5 ; 2,7 ; 4,3).
- **Ce qui s'est passé** : `sigma` est un nombre par série. Contournement : **5 séries**
  `y_0`, `y_2`… d'une mesure chacune (5 fichiers), et l'adaptateur écrit **5 fois la même
  courbe** dans `sorties.npz` sous les 5 noms. Le YAML passe de 3 à 15 lignes pour les
  sorties, et les figures montrent 5 panneaux d'un point (incident 5).
  Un sigma relatif (« 10 % de la valeur ») est courant dans la littérature et dans les
  mesures réelles (capteurs à précision relative).
- **Solution proposée** : accepter dans le fichier de mesures une **3ᵉ colonne optionnelle,
  sigma** (alors `sigma` absent du YAML), et/ou `sigma: {pourcent: 10}` dans le YAML.
  Côté code, rien ne change (C_D est déjà un vecteur).
- **Statut** : proposé (format).

### Incident 10 — Pas de vue des corrélations entre paramètres (friction)

- **Ce qui s'est passé** : le posterior gauss-linéaire de a, b, c est fortement corrélé
  (l'exemple ies trace des nuages de points 2 à 2). `esmda results` ne montre que les
  marges (histogrammes) : impossible de voir que a et b se compensent sans écrire du code.
- **Solution proposée** : quand il y a des paramètres scalaires (jusqu'à ~6), ajouter une
  figure de nuages de points 2 à 2 prior / posterior, et afficher la matrice de corrélation
  du posterior dans le résumé.
- **Statut** : proposé.

### Incident 11 — « abscisses de 0 à 0 » (détail)

- `esmda check` écrit « 1 mesure, abscisses de 0 à 0 » pour une série d'un point.
  Proposé : « 1 mesure, en 0 ».
- **Statut** : proposé (correction minime, à faire avec l'incident 3).

---

## Cas 3 : oscillateur anharmonique (iterative_ensemble_smoother)

**Source** : `docs/source/Oscillator.py` d'iterative_ensemble_smoother 1.3.0, d'après Asch,
Bocquet & Nodet, *Data Assimilation*, § 6.3.4 (cité par l'exemple). Énoncé copié du code :
x_{k+1} = x_k (2 + ω² − λ² x_k²) − x_{k−1}, x_0 = 0, x_1 = 1, K = 2500 pas ; vérité
ω = 3,5e-2, λ = 3e-4 ; 50 mesures en k = 0, 50, …, 2450, écart-type max(5 ; 0,2 |x_k|),
tirées avec `default_rng(12345)` ; prior **uniforme** ω ~ U(0,025 ; 0,045), λ ~ U(0,0002 ;
0,0004), traité par anamorphose (N(0, 1) → uniforme par Φ puis quantile : **exactement** ce
que fait la loi `uniforme` d'esmda) ; Ne = 100 ; ESMDA avec `alpha=np.array([8, 4, 2, 1])`
(normalisé à Σ 1/α = 1), `seed=42`, `truncation=1.0`.

**Montage** : `cas_litterature/oscillateur/` : `oscillateur.py` (modèle vectorisé et
mesures, mêmes tirages), `generer_mesures.py` (écrit les 50 fichiers de mesures **et le
YAML**, voir incident 12), `modele.py` (adaptateur), `calcul.yaml`, `comparer.py`
(posterior exact par la règle de Bayes sur une grille 301 × 301 du support du prior ; ies
avec le code de l'exemple, α = [8, 4, 2, 1] et α = 4 × 4).

**Résultats** (moyenne ± écart-type du posterior) :

| | ω | λ |
|---|---|---|
| exact (grille 301²) | 3,4555e-2 ± 9,61e-4 | 3,0439e-4 ± 8,00e-6 |
| esmda, α = 4 × 4, graine 1 | 3,4481e-2 ± 1,19e-3 | 3,0447e-4 ± 9,42e-6 |
| esmda, graines 2 à 5 | 3,443e-2 à 3,506e-2, ± 1,09e-3 à 1,22e-3 | 2,998e-4 à 3,051e-4, ± 8,99e-6 à 1,01e-5 |
| ies, α = [8, 4, 2, 1] (l'exemple) | 3,4533e-2 ± 1,03e-3 | 3,0422e-4 ± 8,40e-6 |
| ies, α = 4 × 4 | 3,4828e-2 ± 1,11e-3 | 3,0180e-4 ± 9,21e-6 |

Les moyennes sont retrouvées. Avec α constant, esmda **et** ies surestiment l'écart-type
d'environ 15 à 25 % à Ne = 100 ; le schéma décroissant de l'exemple fait mieux (+7 %).
**Pas de bug de calcul** ; la loi `uniforme` d'esmda est l'anamorphose de l'exemple.

### Incident 12 — 50 mesures à sigma propre : l'outil devient inutilisable (bloquant)

- **Ce que je faisais** : déclarer les 50 mesures de l'exemple, chacune avec son sigma.
- **Ce qui s'est passé** : conséquence directe de l'incident 9, à l'échelle :
  - 50 séries d'une mesure : impossible à écrire à la main, il a fallu **générer le YAML**
    (`generer_mesures.py`, 205 lignes de YAML produites) et 50 fichiers de mesures ;
  - l'adaptateur écrit la même trajectoire (100 × 2500) **50 fois** dans `sorties.npz` :
    **101 Mo par itération**, **486 Mo** pour le dossier de résultats d'un modèle à 2
    paramètres et 2500 pas ;
  - `esmda run` affiche 50 lignes d'écart par itération (250 au total), `esmda results`
    57 lignes, la figure des sorties 50 panneaux d'un point (incident 5).
- **Solution proposée** : celle de l'incident 9 (sigma par mesure, 3ᵉ colonne du fichier) :
  une série `x` d'un fichier de 50 lignes, une courbe dans `sorties.npz` (2 Mo). En plus,
  limiter l'affichage par itération (écart global + les 5 séries les plus mal ajustées,
  au-delà de 10 séries).
- **Statut** : proposé.

### Incident 13 — α constant seulement (friction)

- **Ce que je faisais** : reprendre `alpha = [8, 4, 2, 1]` de l'exemple.
- **Ce qui s'est passé** : esmda impose α = Na à chaque itération. Le schéma de l'exemple
  n'est pas reproductible ; ici il donne un posterior plus proche de l'exact (écart-type
  de ω : 1,03e-3 contre 1,11e-3 à 1,22e-3 avec α constant, exact 9,61e-4).
- **Solution proposée** : clé optionnelle `alphas: [8, 4, 2, 1]` dans la section `esmda`
  (normalisée à Σ 1/α = 1, avec un message si la liste ne l'est pas ; `iterations` déduit
  de sa longueur). Le cœur prend déjà α en argument ; seuls `config.py` et `workflow.py`
  changent. L'empreinte de reprise doit inclure la liste.
- **Statut** : proposé (format).

### Incident 14 — Figure de `check` : légende de 50 entrées (détail)

- Le panneau « Mesures » a une entrée de légende par série : 50 entrées qui débordent de
  la figure ; matplotlib affiche dans la console
  `UserWarning: Tight layout not applied…`, inquiétant pour un utilisateur.
- **Solution proposée** : pas de légende au-delà de ~10 séries (ou légende hors du cadre),
  et filtrer cet avertissement.
- **Statut** : **clos, corrigé** (décision du 2026-12-09) : légende seulement jusqu'à 10
  séries (au-delà, les 10 couleurs de matplotlib se répètent et la légende ne permet plus
  d'identifier une série) ; au-delà, pas de légende et le titre donne le nombre,
  « Mesures (50 séries) ». Les noms restent dans le résumé texte de `check`.
  L'avertissement de `tight_layout` disparaît sans filtre (test à 50 séries, qui échoue sans
  la correction).

### Incident 15 — Graduations illisibles pour de petites valeurs (détail)

- Histogramme de λ (valeurs ~3e-4) : les graduations « 0.000200 … 0.000400 » se
  chevauchent (figure de `check`).
- **Solution proposée** : notation scientifique automatique sur l'axe
  (`ax.ticklabel_format(style="sci", scilimits=(-3, 4))`) ou rotation des graduations.
- **Statut** : **clos, corrigé** (décision du 2026-12-09) : `scilimits=(-3, 3)` sur les deux
  axes de toutes les figures (`_axes` dans `report.py`). Sous 1e-3 ou à partir de 1e3, les
  graduations sont courtes et le facteur commun (« 1e−4 », « 1e3 ») s'affiche une fois au
  bout de l'axe ; entre les deux, rien ne change (10.5 reste 10.5). Seuil haut à 1e3 voulu
  par l'utilisateur : une profondeur 1500–2500 s'affiche 1.5–2.5 avec « 1e3 ».

---

## Cas 4 : subsidence de Geertsma, 5 paramètres uniformes (dageo)

**Source** : `examples/geertsma_parameter_estimation.py` de dageo (code source du dépôt,
version postérieure à la 1.1.2 publiée). Modèle : disque de Geertsma (1973) tel
qu'implémenté par dageo (`dageo/geertsma.py`, `Geertsma._disc_solution`). Énoncé copié du
code : pression initiale 20 MPa, chute 5 MPa ; vérité profondeur 2000 m, rayon 1000 m,
épaisseur 50 m, cm 1e-9 /Pa, ν 0,25 ; priors uniformes [1500, 2500], [500, 1500],
[20, 100], [0,5e-9, 2e-9], [0,15, 0,35] ; 441 mesures sur une grille 21 × 21 de
−3000 à 3000 m, bruit 0,5 mm (`default_rng(4242)`) ; Ne = 100 ; `alphas=4` ; paramètres
**écrêtés aux bornes** après chaque mise à jour (`callback_post=restrict_parameters`).

**Montage** : `cas_litterature/geertsma/`. Le module de dageo importe `torch` (plusieurs Go)
pour une formule fermée : la formule est recopiée dans `geertsma.py`, vectorisée, et
**vérifiée identique** à la classe d'origine (écart relatif max 1,1e-15 sur 20 jeux de
paramètres tirés au hasard). Ce n'est pas un incident d'esmda.

**Résultats** (moyenne ± écart-type du posterior ; k = cm · h · (3 − 4ν), la combinaison dont
dépend l'amplitude) :

| | vérité | référence (importance, 2e6 tirages, ESS 362) | esmda | dageo |
|---|---|---|---|---|
| profondeur | 2000 | 1979 ± 34 | 1976 ± 40 | 1990 ± 30 |
| rayon | 1000 | 981 ± 162 | 1009 ± 139 | 945 ± 115 |
| épaisseur | 50 | 56,6 ± 24,3 | 48,7 ± 19,6 | 58,4 ± 20,6 |
| cm | 1e-9 | 1,18e-9 ± 4,4e-10 | 1,19e-9 ± 3,8e-10 | 1,21e-9 ± 3,8e-10 |
| ν | 0,25 | 0,252 ± 0,057 | 0,268 ± 0,052 | 0,250 ± 0,056 |
| k | 1,0e-7 | 1,33e-7 ± 8,1e-8 | 1,13e-7 ± 6,4e-8 | 1,39e-7 ± 6,6e-8 |

La référence n'a que 362 tirages effectifs : elle ne permet qu'une comparaison grossière.
esmda, dageo et la référence concordent à moins d'un écart-type sur chaque paramètre ;
écart aux mesures du posterior : 1,08 σ. Seules la profondeur (bande réduite à 17 %) et en
partie le rayon (58 %) sont contraints ; épaisseur, cm et ν ne le sont pas séparément
(bandes à 93–95 %), ce qu'on attend du modèle. **Pas de bug de calcul.**

Différence de méthode, en faveur d'esmda : dageo écrête aux bornes, ce qui empile des
membres **exactement** sur les bornes (posterior : 2 membres sur 100 pour l'épaisseur, 4
pour cm, 2 pour ν) ; la loi `uniforme` d'esmda (anamorphose) respecte les bornes sans en
créer (0 membre sur une borne).

### Incident 16 — Mesures sur une grille 2D (friction)

- **Ce que je faisais** : déclarer 441 mesures de subsidence repérées par (x, y).
- **Ce qui s'est passé** : une série est une courbe sur une abscisse 1D strictement
  croissante. Contournement : abscisse = **numéro du point** (0 … 440), dans le fichier de
  mesures et dans `sorties.npz`. Conséquences :
  - esmda **interpole linéairement entre deux numéros de point**, ce qui n'a aucun sens
    physique. Ici c'est sans effet parce que le code calcule exactement aux points de
    mesure ; mais si le code sortait sur d'autres points, le résultat serait faux
    **sans aucun message** ;
  - la figure des sorties trace la carte dépliée ligne après ligne : des « dents de
    scie » (une par ligne de la grille), illisibles, alors que la donnée est une carte ;
  - les coordonnées (x, y) n'apparaissent nulle part dans la configuration.
  Les mesures repérées dans l'espace (cartes, capteurs dispersés, puits) sont courantes.
- **Solution proposée** : un type de série « aux points de mesure » : le fichier de
  mesures porte ses coordonnées (colonnes `x y valeur`, ou seulement `valeur`), et le code
  doit fournir exactement une valeur par mesure, sans abscisse et **sans interpolation**
  (forme (Ne, n) vérifiée). Les figures tracent alors mesure contre calcul (nuage
  calcul = mesure), ou une carte si les coordonnées sont 2D.
- **Statut** : proposé (format).

---

## Cas 5 : réservoir 2D, champ de log-perméabilité (dageo)

**Source** : `examples/basicreservoir.py` de dageo ; simulateur `dageo.Simulator` et
générateur `dageo.RandomPermeability` de dageo 1.1.2. Énoncé copié du code : grille 30 × 25
(750 cellules) ; log-perméabilité de moyenne 3, champ gaussien de covariance gaussienne
anisotrope (longueurs 10 × 10 cellules, rotation 45°, variance 1, réglages par défaut de
`RandomPermeability`), **écrêté** à [0,5 ; 5] ; puits par défaut (coins, 180 et 120) ;
pression mesurée en cellule (1, 1) à 11 instants (pas de 1e-4), σ = 0,5 ;
`default_rng(1848)` ; Ne = 100 ; `alphas=4` ; écrêtage à [0,5 ; 5] après chaque mise à jour.

**Montage** : `cas_litterature/reservoir_2d/` : `reservoir.py` (réglages, tirages et
simulateur de l'exemple), `modele.py` (adaptateur), `config.yaml` (contournement, voir
incident 17), `comparer.py` (dageo comme dans l'exemple ; carte de corrélation a priori de
la cellule centrale et moyennes posterior dans `comparaison.png`, non versionnée).

**Résultats** :

| | écart aux données (σ) | RMSE moyenne / vérité | écart-type moyen par cellule |
|---|---|---|---|
| prior de l'exemple (dageo) | — | 1,221 | 0,960 |
| prior esmda (contournement) | — | 1,206 | 0,994 |
| posterior dageo | 1,16 | 1,217 | 0,932 |
| posterior esmda | 1,17 | 1,204 | 0,964 |

Une seule cellule mesurée contraint très peu le champ (la RMSE ne baisse presque pas, ni
avec dageo ni avec esmda) : les deux calent les données de la même façon. Mais le prior
d'esmda n'est pas celui de l'exemple, et ses champs n'ont pas la bonne structure (incident 17).

Remarque : le prior de l'exemple est une gaussienne **écrêtée** (et les mises à jour aussi),
c'est-à-dire une forme de troncature ; c'est un cas concret pour la question ouverte
« la normale tronquée casse-t-elle ES-MDA ? » (docs/decisions.md, P23).

### Incident 17 — Pas de champ 2D (bloquant)

- **Ce que je faisais** : déclarer le champ de log-perméabilité 30 × 25 avec son prior
  gaussien anisotrope.
- **Ce qui s'est passé** : esmda ne connaît que des scalaires et des courbes 1D.
  Contournement le plus proche : une « courbe » de 750 points sur l'abscisse « numéro de
  cellule » (ordre Fortran), noyau gaussien, longueur 10. Résultat (`comparaison.png`) :
  - le prior de l'exemple corrèle une cellule avec une **tache** 2D allongée à 45° ;
  - le contournement la corrèle avec une **bande horizontale** (sa ligne de la grille),
    qui de plus déborde d'une ligne sur la suivante par le numéro de cellule ;
  - le posterior hérite de ces rayures. Aucune corrélation selon y, aucune anisotropie.
  Le calcul ne signale rien : c'est le prior qui est faux.
  Les champs 2D (et 3D) sont **le** cas d'usage historique d'ES-MDA (perméabilité,
  porosité, Emerick & Reynolds 2013 ; ici l'exemple de dageo).
- **Solution proposée** : une abscisse **2D** déclarée par grille régulière
  (`abscisses: grille: {x: {debut, fin, points}, y: {…}}`), un noyau sur la distance 2D
  avec longueurs par axe et angle de rotation. Pour quelques milliers de cellules, la
  méthode actuelle (matrice de corrélation n × n, valeurs propres) suffit : 750 cellules
  = 4,5 Mo. Au-delà (~10⁴ cellules : 800 Mo), il faudra un tirage par FFT (plongement
  circulant). `parametres.npz` donnerait `logperm` de forme (Ne, nx, ny), plus les
  abscisses `logperm.x`, `logperm.y`. Déjà noté « plus tard » dans `docs/decisions.md`
  (P21) ; ce cas montre que c'est la limite la plus forte rencontrée.
- **Statut** : proposé (format et prior).

### Incident 18 — `python3` des commandes = l'interpréteur d'esmda (friction)

- **Ce que je faisais** : lancer `esmda run` (environnement du projet) avec un adaptateur
  qui importe dageo (installé dans un autre environnement).
- **Ce qui s'est passé** : `ModuleNotFoundError: No module named 'dageo'`, puis
  « la commande de calcul a échoué (code de retour 1) ». esmda **préfixe le PATH** avec le
  dossier de son propre interpréteur : `python3` dans `calcul.yaml` est toujours celui
  d'esmda, même si l'utilisateur a activé un autre environnement pour son code. C'est
  documenté (README, `calcul.yaml`), mais surprenant quand le code a ses propres
  dépendances. Contournement : lancer esmda depuis l'environnement du code, ou écrire le
  chemin complet de l'interpréteur dans `calcul.yaml`.
- **Solution proposée** : ne plus préfixer le PATH, et exporter plutôt `$PYTHON`
  (l'interpréteur d'esmda) pour qui en a besoin ; ou au moins rappeler dans le message
  d'échec quel `python3` a été utilisé.
- **Statut** : proposé.

---

## Cas 6 : régression linéaire, 25 coefficients, Ne = 30 (iterative_ensemble_smoother)

**Source** : `docs/source/LinearRegression.py` d'iterative_ensemble_smoother 1.3.0. Énoncé
copié du code : g(x) = A x, A (100 × 25) gaussienne ; vérité x = linspace(−1, 1, 25) ;
observations g(x_vrai) + N(0, 1) ; prior x ~ N(0, 1) indépendants ; Ne = 30 ; `alpha=5` ;
`default_rng(42)`. L'exemple rappelle qu'avec Σ 1/α = 1, ES-MDA donne la bonne moyenne
dans le cas gauss-linéaire (Emerick & Reynolds 2013).

**Montage** : `cas_litterature/regression_lineaire/` : `probleme.py`, `modele.py`,
`config.yaml` (25 coefficients en une « courbe » sur leur numéro, longueur de corrélation
0,001 : voir incident 19 ; 100 observations en une série sur leur numéro : même
contournement que l'incident 16), `comparer.py` (posterior exact par Kalman, ies).

**Résultats** (écart de la moyenne à l'exacte, en écarts-types posterior ; rapport des
écarts-types à l'exact ; sur les 25 coefficients) :

| | écart moyen | écart max | rapport moyen | rapport min–max |
|---|---|---|---|---|
| esmda, graines 1 à 4 | 0,45 à 0,92 | 1,36 à 3,35 | 0,74 à 0,82 | 0,51 à 1,14 |
| ies, graine de l'exemple et 3 autres | 0,48 à 1,02 | 1,23 à 3,85 | 0,69 à 0,78 | 0,50 à 1,24 |

Avec 30 membres pour 25 paramètres, esmda **et** ies sous-estiment l'écart-type d'environ
25 % et placent la moyenne à environ un écart-type de l'exacte : c'est l'effet connu des
petits ensembles (bruit d'échantillonnage des covariances), identique dans les deux
bibliothèques. **Pas de bug de calcul.** (L'exemple ies le dit : « Increasing
`num_ensemble` will increase the quality of the solution ».)

### Incident 19 — Vecteur de paramètres indépendants (friction)

- **Ce que je faisais** : déclarer 25 coefficients N(0, 1) indépendants.
- **Ce qui s'est passé** : deux possibilités, toutes deux maladroites :
  - 25 entrées scalaires dans le YAML (75 lignes), et un `parametres.npz` à 25 clés que
    l'adaptateur doit réassembler ;
  - une « courbe » sur l'abscisse « numéro » avec `longueur_correlation: 0.001` : le noyau
    devient l'identité (corrélation exp(−0,5 × 1000²) = 0 entre voisins). Ça marche, mais
    l'astuce n'est écrite nulle part, et `esmda check` trace alors 25 points reliés comme
    une courbe.
  Les vecteurs de paramètres indépendants sont fréquents (coefficients, multiplicateurs
  par zone, par couche).
- **Solution proposée** : un noyau `independant` (sans longueur de corrélation), et/ou
  une clé `taille: 25` pour un paramètre vectoriel sans abscisse (`parametres.npz` :
  forme (Ne, 25)).
- **Statut** : proposé.

---

## Cas 7 : essai de pompage, solution de Theis (genES-MDA)

**Source** : exemple `Examples/Examples_book/Test1_WellFunction` de genES-MDA
(github.com/ValeriaTodaro/genES-MDA ; Todaro, D'Oria, Tanda, Gómez-Hernández, *Computers &
Geosciences* 167, 105210, 2022). Lu dans le code : rabattement de Theis
s = Q/(4πT)·W(u), u = r²S/(4Tt), W(u) = −Ei(−u) ; Q = 5e-4 m³/s, r = 15 m,
t = 60, 120, …, 7200 s ; vérité T = 8e-4 m²/s, S = 2e-6 (`Par.txt`) ; prior uniforme
T ∈ [1e-5, 1e-3], S ∈ [1e-6, 1e-5] (`ConstantRandom`, puis mise à jour en log) ;
variance d'erreur 1e-6 ; Ne = 30 ; 4 itérations à α **géométriques** (`alpha_geo = 5` :
α ≈ [156 ; 31,2 ; 6,24 ; 1,25]) ; inflation des anomalies × 1,01 ; perturbations des
données tirées **une seule fois** pour toutes les itérations.

**Montage** : `cas_litterature/theis/` : `theis.py` (formule **réécrite**, pas copiée),
`modele.py`, `config.yaml`, mesures reprises de `Obs.txt` (colonnes temps et
rabattement), `comparer.py` (posterior exact sur une grille 1201 × 1201, raffinée sur
± 10 écarts-types). Vérification : le modèle à la vérité reproduit les mesures à 0,05 σ
près ; les « mesures » de l'exemple sont la solution exacte **arrondie à 4 chiffres, sans
bruit** (alors que σ = 1e-3 est supposé) : un posterior très au-dessous de 1 σ est donc
attendu.

**Pas de comparaison directe avec genES-MDA** : exécuter le script téléchargé de
l'exemple a été refusé par les garde-fous de l'environnement (code tiers non vérifié) ;
je ne l'ai pas contourné. La référence est le posterior exact.

**Résultats** :

| | T (m²/s) | S |
|---|---|---|
| vérité | 8,0000e-4 | 2,0000e-6 |
| exact (grille) | 8,0000e-4 ± 1,58e-6 | 2,0001e-6 ± 3,29e-8 |
| esmda, Na = 4, graine 1 | 8,0016e-4 ± 1,96e-6 | 1,9947e-6 ± 3,86e-8 |
| esmda, Na = 4, graines 2, 4, 5 | 7,98e-4 à 8,004e-4, ± 2,1e-6 à 3,5e-6 | 1,996e-6 à 2,003e-6, ± 3,9e-8 à 4,8e-8 |
| esmda, Na = 4, **graine 3** | **7,8919e-4 ± 1,75e-5** | 2,0011e-6 ± 6,32e-8 |

Écart aux mesures du posterior selon le nombre d'itérations (α = Na constant) :

| graine | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Na = 4 | 0,24 σ | 0,29 σ | **8,67 σ** | 1,37 σ | 0,24 σ |
| Na = 8 | 0,13 σ | 0,17 σ | 0,18 σ | 0,17 σ | 0,15 σ |
| Na = 16 | 0,12 σ | 0,13 σ | 0,14 σ | 0,14 σ | 0,14 σ |

L'écart aux mesures du prior est d'environ 800 à 900 σ : avec seulement 4 pas à α = 4, la
première mise à jour est trop forte pour ce modèle non linéaire et une graine sur cinq ne
converge pas (graine 3 : posterior à 8,7 σ, écart-type de T 11 fois trop grand, membres
de 11 à 28 σ). Avec 8 itérations, toutes convergent. C'est la raison d'être des α
décroissants de l'exemple (premier pas à α ≈ 156), impossibles dans esmda (incident 13).
**Pas de bug de calcul**, mais un défaut d'usage grave : l'incident 20.

### Incident 20 — Non-convergence non signalée (bug silencieux)

- **Ce que je faisais** : relancer le cas avec d'autres graines.
- **Ce qui s'est passé** : graine 3, `esmda run` se termine par « Inversion terminée : 4
  itérations » ; le posterior est à **8,67 σ** des mesures (tous les membres entre 11 et
  28 σ), l'écart-type de T est 11 fois l'exact et sa moyenne à 7 écarts-types de
  l'exacte. Rien ne signale le problème : il faut lire la dernière ligne d'écart et savoir
  que « ≈ 1 » est attendu. `esmda results` affiche aussi le résultat sans réserve.
- **Solution proposée** :
  1. à la fin de `esmda run` et dans `esmda results`, **avertir** si l'écart aux mesures du
     posterior dépasse un seuil (par exemple 2 σ) : « l'inversion n'a pas convergé ;
     augmentez `iterations` (ou utilisez des α décroissants) » ;
  2. signaler aussi le cas inverse (écart ≪ 1 : sigma probablement surestimé, comme ici
     avec des mesures non bruitées) ;
  3. incident 13 : α décroissants.
  Le 1 est quelques lignes dans `workflow.py` / `report.py`, sans effet sur les résultats.
- **Statut** : **corrigé** pour le point 1 (branche `correction-suite-benchmark-litterature`,
  décision de l'utilisateur du 2026-12-09) : au-delà de 2 σ, `esmda run` et `esmda results`
  affichent « ATTENTION : l'inversion n'a pas convergé » et proposent seulement d'augmenter
  `iterations`. Sur la graine 3 : « rabattement (8.67 sigma). Augmentez `iterations`
  (actuellement 4) ». Point 2 (écart ≪ 1) : **rejeté** (décision du 2026-12-09) : un sigma surestimé rend seulement le posterior trop large, et un petit écart est aussi normal (peu de mesures par paramètre, mesures synthétiques sans bruit) ; un message ferait de fausses alertes. Point 3 (α décroissants) : écarté du message. **Incident clos.**
