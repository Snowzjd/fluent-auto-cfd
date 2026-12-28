"""Independent console entry point for the existing-Case subset of Auto CFD."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if (
    __name__ == "__main__"
    and getattr(sys.flags, "safe_path", False)
    and not getattr(sys, "frozen", False)
):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from auto_cfd import dispatch
from fluent_cfd import __version__ as VERSION
from fluent_cfd.casework import commands


def parser():
    app = argparse.ArgumentParser(
        prog="AutoCFD",
        description="Fluent Auto CFD | protected Case continuation and offline evidence review",
    )
    app.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    actions = app.add_subparsers(dest="command", required=True)
    actions.add_parser(
        "discover", help="list detected Fluent launchers without starting Fluent"
    )
    commands.register(actions)
    return app


def main(argv=None):
    args = parser().parse_args(argv)
    if (
        getattr(args, "plots", False)
        or getattr(args, "regenerate_plots", False)
        or (getattr(args, "case_action", None) == "review" and args.verify is not None)
    ):
        # Keep the executable directory read-only and isolate the plot cache per process.
        with TemporaryDirectory(
            prefix="autocfd-plot-", ignore_cleanup_errors=True
        ) as cache:
            previous = os.environ.get("MPLCONFIGDIR")
            os.environ["MPLCONFIGDIR"] = cache
            try:
                return dispatch(args)
            finally:
                if previous is None:
                    os.environ.pop("MPLCONFIGDIR", None)
                else:
                    os.environ["MPLCONFIGDIR"] = previous
    return dispatch(args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
