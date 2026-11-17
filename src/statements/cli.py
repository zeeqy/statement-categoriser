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
def render(
    out: Path = typer.Option(Path("data/synthetic/statement_maybank.pdf"), help="Output PDF"),
    months: int = typer.Option(1, help="Months on the statement"),
    seed: int = typer.Option(7, help="Random seed"),
) -> None:
    """Render a synthetic statement PDF in the Maybank layout."""
    from statements.synth.generator import generate
    from statements.synth.render_pdf import render_maybank

    df = generate(months=months, seed=seed, opening_balance=2500.0)
    render_maybank(df, out, opening_balance=2500.0)
    typer.echo(f"Wrote {len(df)} transactions to {out}")


@app.command()
def parse(
    pdf: Path = typer.Argument(..., exists=True, dir_okay=False, help="Statement PDF"),
    out: Path = typer.Option(Path("tx.csv"), help="Output CSV"),
    bank: str | None = typer.Option(None, help="Force a bank adapter (default: auto-detect)"),
) -> None:
    """Parse a statement PDF into a CSV and check the running balance."""
    from statements.parser import ParseError
    from statements.parser import parse as parse_pdf

    try:
        res = parse_pdf(pdf, bank=bank)
    except ParseError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e
    out.parent.mkdir(parents=True, exist_ok=True)
    res.transactions.to_csv(out, index=False)
    bad = len(res.failed_rows)
    typer.echo(f"{res.bank}: {len(res.transactions)} rows -> {out}")
    typer.echo(f"Reconciliation: {bad} row(s) failed; closing balance match: {res.closing_ok}")
    if bad:
        typer.echo(res.failed_rows.to_string(index=False))
        raise typer.Exit(2)


@app.command()
def version() -> None:
    """Print the package version."""
    from statements import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
