"""Ligne de commande : `esmda check config.yaml` et `esmda run config.yaml`."""
import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config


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
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"Erreur de configuration :\n  {e}", file=sys.stderr)
        return 2

    if args.commande == "check":
        from .check import plot, summary
        print(summary(cfg))
        out = Path(args.figure) if args.figure else Path(args.config).with_name("esmda_check.png")
        try:
            print(f"\nFigure du prior et des données : {plot(cfg, out)}")
        except OSError as e:
            print(f"Erreur : impossible d'écrire la figure « {out} » : {e.strerror or e}.", file=sys.stderr)
            return 1
        print("Configuration valide.")
        return 0

    from .workflow import RunError, run
    try:
        run(cfg)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
