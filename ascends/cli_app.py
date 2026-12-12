"""Shared Typer application wiring for ASCENDS CLI."""

import sys

import typer
import typer.main as _typer_main

# Windows consoles and redirected output may use a legacy code page; never crash
# on a character it cannot show (column names, units such as "°C").
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


class _CmdOrder(_typer_main.TyperGroup):
    """Keep the most common commands first in help output."""

    DESIRED = ["gui", "correlation", "train", "parity-plot", "shap", "predict"]

    def list_commands(self, ctx):
        names = list(self.commands.keys())
        ordered = [name for name in self.DESIRED if name in names]
        remainder = [name for name in names if name not in self.DESIRED]
        return ordered + remainder


app = typer.Typer(cls=_CmdOrder, no_args_is_help=True, add_completion=False)
