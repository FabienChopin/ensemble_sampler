---
name: tests
description: Concevoir, écrire, modifier, supprimer ou relire des tests d'esmda (tests/). À charger avant de toucher à un test, avant de corriger un bug ou d'ajouter un comportement (le test vient d'abord), et pour relire la suite de tests.
---

# Tests d'esmda

**But.** Un test échoue quand, et seulement quand, un comportement promis par esmda casse ;
et son nom dit alors ce qui a cassé. Un test qui ne protège aucune promesse est supprimé.

Sources : *Software Engineering at Google*, ch. 12 (Unit Testing) et 13 (Test Doubles) ;
K. Beck, *Test Desiderata* ; workflow « tests d'abord » d'Anthropic pour Claude Code ;
études sur les tests écrits par IA (couverture élevée, défauts non détectés : seul le
mutation testing le révèle) ; vérification de codes scientifiques (cas à réponse connue).

## Le piège à éviter : le test qui recopie le code

Un test écrit en lisant le code reproduit ce que fait le code, bugs compris : il passe
toujours et ne prouve rien. Les tests partent de **ce qu'esmda promet** (README, guide,
`docs/decisions.md`, le développeur), jamais de l'implémentation. La réponse attendue vient
d'ailleurs que du code testé : un calcul indépendant, la physique, la référence enregistrée,
le développeur.

## Démarche

### A. Nouveau comportement ou bug corrigé : le test d'abord

1. Écrire la promesse en une phrase (« une loi lognormale donne toujours une valeur > 0 »).
   Si elle n'est écrite nulle part, la faire valider par le développeur.
2. Écrire le test, le lancer : il **échoue**, et pour la bonne raison (pas une erreur
   d'import ou de syntaxe). Pour un bug : le test reproduit le bug avant toute correction.
3. Le montrer au développeur (nom + ce qu'il vérifie) ; ne plus le modifier ensuite pour
   faire passer le code.
4. Écrire le code ; le test passe ; `pytest` entier passe.

### B. Test existant modifié ou nouveau test d'un comportement déjà là

Casser volontairement le comportement dans le code (une ligne), vérifier que le test
échoue, remettre le code. Un test jamais vu échouer peut ne rien tester.

### C. Un test casse après un changement

- Le comportement a changé **volontairement** : le dire au développeur, nommer le test,
  le modifier avec son accord.
- Sinon : c'est le code qui est faux. **Jamais** retoucher un test pour le faire passer
  sans le dire.
- Le test casse alors que le comportement n'a pas changé (simple réorganisation,
  message reformulé) : le test est mal écrit (règles 1 et 4) ; le réécrire et le signaler.

## Règles

1. **Passer par l'interface publique.** Tester comme un utilisateur se sert d'esmda :
   commandes (`esmda.cli.main`, `python -m esmda`), YAML, fichiers `.npz`. Exception : un
   **calcul pur** (`core`, `prior`, `data`, calculs de `report`) se teste directement, avec
   ses entrées et sa sortie, y compris un `_helper` dont le résultat ne finit que dans une
   figure (illisible par un test).
2. **Vérifier l'état, pas les appels.** On regarde le résultat (valeurs, fichiers, code de
   retour), jamais quelles fonctions ont été appelées. **Pas de mock du code d'esmda** : le
   vrai code, tant qu'il est rapide et déterministe. Un double seulement pour l'extérieur
   (écran, horloge) : un petit modèle Python dans le test tient lieu de code de calcul.
3. **Un comportement par test, nommé d'après lui** : `test_<action>_<résultat attendu>`,
   en anglais (`test_bad_truth_file_refused`). Un « and » dans le nom : deux tests.
   Plusieurs `assert` décrivant ce comportement, oui.
4. **Textes affichés, erreurs comprises : les faits, pas la formulation.** Vérifier le code
   de retour ou le type d'erreur (`ConfigError`, `RunError`, `ResultsError`), l'absence de
   `Traceback`, et les noms et nombres dont l'utilisateur a besoin (`« a »`, le fichier, la
   valeur fautive). Jamais la phrase : reformuler un message ne casse aucun test.
5. **Valeurs exactes** contre un calcul indépendant, un cas à réponse connue ou
   `tests/reference/exemple.npz`. Tolérance seulement d'arrondi flottant, écrite avec sa
   raison. Pas de propriétés statistiques de la méthode (couverture à 95 %, Σ 1/α = 1) ni
   de seuil tiré du chapeau.
6. **Complet et concis (DAMP plutôt que DRY).** Le corps du test contient tout ce qu'il faut
   pour le comprendre : les valeurs dont dépend le résultat y sont écrites. Une aide de
   `conftest.py` construit le décor (`petit_cas`), elle ne cache pas une valeur vérifiée
   ni une assertion.
7. **Pas de logique dans ce qui est vérifié.** Les cas vont dans une table
   `@pytest.mark.parametrize` (avec des `id` lisibles), pas dans une boucle ou un `if` du
   test. Un test se vérifie d'un coup d'œil ; s'il faudrait le tester, il est trop malin.
8. **Disposition donnée / quand / alors**, séparées par une ligne vide.
9. **Chaque test n'utilise que ce qu'il teste** : un petit modèle écrit dans le test.
   `exemple/` ne sert qu'aux tests de l'exemple (`test_exemple.py`, non-régression).
10. **Déterministe et indépendant** : graines fixées, `tmp_path`, aucun ordre requis,
    parallèle (`pytest -n auto`). Décor partagé (`scope="module"`) seulement pour des tests
    qui ne font que le lire.
11. **Pas de doublon au même niveau** : un comportement est vérifié en détail à un seul
    endroit. Un test de bout en bout qui le traverse n'est pas un doublon.
12. **La couverture est un guide.** Une ligne non couverte pose la question « quelle
    promesse n'est pas testée ? ». Jamais de test pour la seule couleur verte.

## À ne pas écrire (tests triviaux)

- Vérifier qu'une constante vaut sa valeur, qu'un objet a ses attributs, qu'une fonction
  existe ou renvoie « quelque chose » (`is not None`, `len > 0`).
- Retaper la formule du code dans le test (même calcul, mêmes bugs) au lieu d'une réponse
  connue autrement.
- Tester numpy, scipy, yaml ou matplotlib : ils sont testés ailleurs.
- Vérifier qu'une figure « existe » sans que ce soit la promesse : on teste les chiffres
  qui la produisent ; l'existence du fichier, une fois, au niveau de la commande.
- Un test par fonction : on teste des comportements.

## Exemples tirés d'esmda

**Cas à réponse connue** (`tests/test_core.py`) : `esmda_update` comparé à la formule
d'Emerick & Reynolds écrite avec les covariances, autre écriture du même calcul, aux
arrondis près (`rtol=1e-8`), pour Ne < Nd, Ne > Nd et Ne = Nd.

**Un comportement par test, décor partagé** (`tests/test_report.py`) : un ancien
`test_results_truth_and_errors` vérifiait six choses. Devenu, entre autres :

```python
@pytest.fixture(scope="module")
def inversion_finie(tmp_path_factory):
    """... Calculée une fois ; les tests n'écrivent rien dans son dossier (vérités dans leur tmp_path)."""

@pytest.mark.parametrize("contenu, faits", [
    ({"porosite": np.array([0.5, 0.6])}, ["porosite", "2 valeur"]),
    ({"autre": 0.5}, ["porosite"]),
], ids=["wrong size", "missing parameter"])
def test_bad_truth_file_refused(inversion_finie, tmp_path, capfd, contenu, faits): ...
```

**Pièges vus à la relecture** : un chiffre seul comme fait (« 2 ») se trouve aussi dans le
chemin du dossier temporaire : retirer le chemin du message, ou choisir une valeur
distinctive ; un fait qui figure dans toutes les erreurs du même fichier ne distingue rien ;
`capfd` accumule : lire la sortie (`capfd.readouterr()`) avant l'action vérifiée.

**Les faits, pas la phrase** :

```python
assert "« a » : 2 valeur(s), 1 attendue(s)" in err        # non : casse si on reformule
assert main([...]) == 1 and "Traceback" not in err         # oui : code de retour, pas de plantage,
assert "« a »" in err                                      #       et le paramètre en cause
```

## Relecture (par un agent indépendant, sur le diff seul)

Pour chaque test ajouté ou modifié, répondre par oui / non, avec le test en cause :

- Quelle promesse protège-t-il, en une phrase ? (sans réponse : le supprimer)
- D'où vient la valeur attendue ? (du code testé lui-même : refuser)
- A-t-il été vu échouer, code cassé ? Casserait-il si on reformulait un message ou
  renommait une fonction interne ?
- Règles 1 à 12 respectées ? Liste « à ne pas écrire » évitée ?

## Audit par mutation (sur demande du développeur seulement)

La couverture dit qu'une ligne a tourné, pas qu'un bug serait vu. L'audit injecte de
petits bugs (`<` → `<=`, `+` → `-`, constante changée) dans `core`, `prior`, `data`, un à
la fois, et lance les tests : chaque bug non détecté est soit un test manquant, soit un
changement sans effet sur le comportement (à justifier dans le rapport). Long : ne pas le
lancer sans accord.

```bash
python tests/mutation.py . --sortie /tmp/mutation.jsonl     # ~20 min sur 8 cœurs
```

Chaque mutant ne lance que les fichiers de test qui exécutent sa ligne, le plus rapide
d'abord, arrêt au premier échec ; un dépôt copié en mémoire par cœur. Survivants connus et
justifiés (2026-12-15) : deux écritures exactes de la mise à jour (`nd < ne` / `<=`,
centrage de ΔM qui s'annule), sorties texte de mise en page (largeurs de colonnes),
apparence et cadrage des figures, tirages du générateur de données synthétiques, physique
multicouche du simulateur jouet (l'exemple n'a qu'une couche).
