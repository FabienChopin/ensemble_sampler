"""Ligne de commande : `esmda check`, `esmda run` et `esmda results`, suivis du fichier YAML."""
import argparse
import sys
from pathlib import Path

from .config import CALCUL_FILE, ConfigError, load_calcul, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="esmda",
        description="Inversion ES-MDA autour d'un code de calcul externe (boîte noire).",
    )
    sub = parser.add_subparsers(dest="commande", required=True, metavar="commande")
    p_check = sub.add_parser("check", help="vérifie la configuration et trace le prior, sans rien lancer")
    p_check.add_argument("config", help="fichier de configuration YAML")
    p_check.add_argument("--figure", help="chemin de la figure (par défaut : à côté du YAML)")
    p_run = sub.add_parser("run", help="lance (ou reprend) l'inversion complète")
    p_run.add_argument("config", help="fichier de configuration YAML")
    p_run.add_argument("--calcul", metavar="FICHIER.yaml",
                       help=f"comment lancer le code de calcul (par défaut : {CALCUL_FILE} à côté du YAML)")
    p_res = sub.add_parser("results", help="figures et résumé d'une inversion terminée : prior contre posterior")
    p_res.add_argument("config", help="fichier de configuration YAML")
    p_res.add_argument("--verite", metavar="FICHIER.npy",
                       help="vraies valeurs des paramètres, si on les connaît (cas synthétique) : "
                            "tableau de Nx valeurs, dans l'ordre de x_current.npy")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"Erreur de configuration :\n  {e}", file=sys.stderr)
        return 2

    if args.commande == "check":
        from .check import plot, summary
        print(summary(cfg))
        calc_path = Path(args.config).with_name(CALCUL_FILE)
        try:
            n = len(load_calcul(calc_path)["commandes"])
            print(f"  lancement du code de calcul : {calc_path} ({n} commande(s))")
        except ConfigError as e:
            print(f"  Attention, `esmda run` ne pourra pas lancer le code de calcul :\n  {e}")
        out = Path(args.figure) if args.figure else Path(args.config).with_name("esmda_check.png")
        try:
            print(f"\nFigure du prior et des données : {plot(cfg, out)}")
        except OSError as e:
            print(f"Erreur : impossible d'écrire la figure « {out} » : {e.strerror or e}.", file=sys.stderr)
            return 1
        print("Configuration valide.")
        return 0

    if args.commande == "results":
        return _results(cfg, args.verite)

    from .workflow import RunError, run
    try:
        calcul = load_calcul(args.calcul or Path(args.config).with_name(CALCUL_FILE))
    except ConfigError as e:
        print(f"Erreur de configuration :\n  {e}", file=sys.stderr)
        return 2
    try:
        run(cfg, calcul)
    except RunError as e:
        print(f"\nErreur :\n{e}", file=sys.stderr)
        return 1
    except OSError as e:
        where = f" ({e.filename})" if e.filename else ""
        print(f"\nErreur système{where} : {e.strerror or e}.\n"
              f"Corrigez le problème (disque plein, droits, fichier supprimé…) puis relancez `esmda run`.",
              file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu. Relancez `esmda run` pour reprendre là où l'inversion s'est arrêtée.",
              file=sys.stderr)
        return 130
    print(f"\nPour voir les résultats : esmda results {args.config}")
    return 0


def _results(cfg, truth):
    from .results import ResultsError, load, plot_outputs, plot_parameters, summary
    try:
        r = load(cfg, truth)
    except ResultsError as e:
        print(f"Erreur :\n  {e}", file=sys.stderr)
        return 1
    print(summary(cfg, r))
    root = cfg["esmda"]["dossier"]
    try:
        f1 = plot_parameters(cfg, r, root / "resultats_parametres.png")
        f2 = plot_outputs(cfg, r, root / "resultats_sorties.png")
    except OSError as e:
        print(f"Erreur : impossible d'écrire les figures dans « {root} » : {e.strerror or e}.", file=sys.stderr)
        return 1
    print(f"\nFigures :\n  {f1}\n  {f2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
