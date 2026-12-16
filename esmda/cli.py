"""`esmda check | run | results config.yaml`."""

import argparse
import sys
from pathlib import Path

from .config import CALCUL_FILE, ConfigError, load_calcul, load_config


def _parser():
    parser = argparse.ArgumentParser(
        prog="esmda",
        description="Inversion ES-MDA autour d'un code de calcul externe.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "check",
        help="vérifie la configuration et trace le prior, sans rien lancer",
    )
    p.add_argument("config")
    p.add_argument(
        "--figure",
        help="chemin de la figure (par défaut : esmda_check.png à côté du "
        "YAML)",
    )
    p.add_argument(
        "--afficher",
        dest="show",
        action="store_true",
        help="ouvre aussi la figure dans une fenêtre",
    )
    p = sub.add_parser("run", help="lance (ou reprend) l'inversion")
    p.add_argument("config")
    p.add_argument(
        "--calcul",
        help=f"comment lancer le code de calcul (par défaut : {CALCUL_FILE} "
        f"à côté du YAML)",
    )
    p = sub.add_parser(
        "results", help="prior contre posterior d'une inversion finie"
    )
    p.add_argument("config")
    p.add_argument(
        "--verite",
        dest="truth",
        help="vraies valeurs des paramètres (.npz, une entrée par nom), si "
        "on les connaît",
    )
    p.add_argument(
        "--afficher",
        dest="show",
        action="store_true",
        help="ouvre aussi les figures dans des fenêtres",
    )
    return parser


def main(argv=None):
    """Run the esmda command line.

    Args:
        argv: Arguments, without the program name; None for sys.argv.

    Returns:
        The exit code: 0 success, 2 configuration error, 1 any other error
        (run, results, system), 130 interrupted.
    """
    args = _parser().parse_args(argv)
    config = Path(args.config)

    from . import report
    from .workflow import RunError, run

    try:
        cfg = load_config(config)
        if args.command == "check":
            figure = (
                Path(args.figure)
                if args.figure
                else config.with_name("esmda_check.png")
            )
            report.check(cfg, figure, args.show)
            try:
                load_calcul(config.with_name(CALCUL_FILE))
            except ConfigError as e:
                print(
                    f"\nAttention : `esmda run` ne pourra pas lancer le code "
                    f"de calcul.\n  {e}"
                )
            print("\nConfiguration valide.")
            if args.show:
                report.show()
        elif args.command == "run":
            run(cfg, load_calcul(args.calcul or config.with_name(CALCUL_FILE)))
            print(f"Pour voir les résultats : esmda results {args.config}")
        else:
            report.results(cfg, report.load(cfg, args.truth), args.show)
            if args.show:
                report.show()
    except ConfigError as e:
        print(f"Erreur de configuration :\n  {e}", file=sys.stderr)
        return 2
    except (RunError, report.ResultsError) as e:
        print(f"\nErreur :\n{e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(
            f"\nErreur système ({e.filename or ''}) : {e.strerror or e}.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(
            "\nInterrompu. Relancez `esmda run` pour reprendre.",
            file=sys.stderr,
        )
        return 130
    return 0
