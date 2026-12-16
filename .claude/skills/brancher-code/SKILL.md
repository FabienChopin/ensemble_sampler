---
name: brancher-code
description: Brancher un nouveau code de calcul sur esmda - écrire l'adaptateur (paramètres vers fichiers d'entrée du code, sorties du code vers sorties.npz) et calcul.yaml. À utiliser quand l'utilisateur veut inverser un autre code, ou aide un collègue à démarrer.
---

# Brancher un code de calcul

esmda ne connaît pas le code. Tout ce qui lui est propre va dans **l'adaptateur**, écrit
une fois, à côté du YAML de l'inversion. Ne rien ajouter au package `esmda` pour un code.

## Le contrat (ne pas en sortir)

Par itération, dans `$DOSSIER` :

| Fichier | Contenu |
|---|---|
| `parametres.npz` (lu) | `p["nom"]` : `(Ne,)` scalaire, `(Ne, n)` courbe ou tableau sans abscisse (paramètre fixé par une liste) ; `p["nom.abscisse"]` : `(n,)`, pour une courbe. Paramètres estimés et fixés (`valeur`) s'y présentent de la même façon |
| `sorties.npz` (écrit) | `"série"` : `(Ne, n)` ; `"série.abscisse"` : `(n,)` croissante, couvrant les mesures ; mesure scalaire (`valeur`) : `"série"` de forme `(Ne,)`, sans abscisse |

Noms = ceux des sections `parametres` et `sorties` du YAML. Les commandes de
`calcul.yaml` ne rendent la main qu'une fois `sorties.npz` écrit (code de retour 0).

## Démarche

1. **Questions à poser** (ne pas deviner) :
   - Comment le code reçoit-il ses paramètres ? (fichier de données à placeholders,
     namelist, arguments…) Quels placeholders pour quel paramètre, abscisses comprises ?
   - Comment le lance-t-on pour un cas ? En local, ou soumis (ccc_msub, sbatch…) avec
     `--wait` ? Combien de cas en parallèle ?
   - Où et sous quelle forme écrit-il ses résultats ? Comment en extraire chaque série
     mesurée (capteur, position, colonne…) et ses instants ?
2. **Code qui lit un CDL (netCDF3)** : partir de `exemple_cdl/adaptateur/` (CDL par nom de variable, fichier texte par colonnes déclarées). Sinon, **partir du modèle** [`modele_adaptateur.py`](modele_adaptateur.py) (deux sous-commandes :
   `preparer` crée un dossier par cas depuis un gabarit à placeholders, `rassembler` lit
   les résultats de chaque cas et écrit `sorties.npz`). Le copier à côté du YAML, remplir
   les trois zones `À ADAPTER`, rien d'autre.
3. **Écrire `calcul.yaml`**, par exemple :
   ```yaml
   commandes:
     - python3 adaptateur.py preparer "$DOSSIER"
     - ccc_msub -E "--wait" -n $(( 2 * $MEMBRES )) lancer_plusieurs_cas.sh "$DOSSIER"
     - python3 adaptateur.py rassembler "$DOSSIER"
   ```
   En local : remplacer la soumission par une boucle sur `"$DOSSIER"/cas_*`.
4. **Tester petit avant de lancer gros** : `membres: 4`, `iterations: 1`, nouveau
   `dossier`, puis `esmda check` et `esmda run`. Ouvrir un `cas_000` à la main et vérifier
   que les placeholders sont bien remplacés. Lire les erreurs d'esmda : elles nomment la
   série et le problème (forme, abscisse, NaN).

## Pièges connus

- Placeholder dont un nom en contient un autre (`@K@` et `@K1@`) : remplacer les plus
  longs d'abord (le modèle le fait).
- Cas en échec : ne pas mettre de zéros à la place ; laisser NaN ou faire échouer
  `rassembler` (esmda refuse et dit quels calculs).
- Les abscisses des sorties sont celles du **code** (ses pas de temps), pas celles des
  mesures : esmda interpole.
