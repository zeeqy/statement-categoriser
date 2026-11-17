"""Command line interface: `statements ...`."""

from pathlib import Path

import typer

app = typer.Typer(help="Parse and categorise Malaysian bank statements.", no_args_is_help=True)


@app.command()
def synth(
    out: Path = typer.Option(Path("data/synthetic/transactions.csv"), help="Output CSV"),
    months: int = typer.Option(12, help="Months of history"),
    seed: int = typer.Option(7, help="Random seed"),
) -> None:
    """Generate a labelled synthetic transaction history."""
    from statements.synth.generator import generate

    df = generate(months=months, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    typer.echo(f"Wrote {len(df)} rows to {out}")


@app.command()
def version() -> None:
    """Print the package version."""
    from statements import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
