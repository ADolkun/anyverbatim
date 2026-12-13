from pathlib import Path

import click

from anyverbatim import atomic
from anyverbatim.contract import load_document
from anyverbatim.errors import ContractError
from anyverbatim.render import TRANSCRIPT_MD, render_markdown, render_transcript
from anyverbatim.ytdlp.runner import redact


@click.command(name="render")
@click.argument("context", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--stdout", "to_stdout", is_flag=True, help="Print the markdown instead of writing it.")
@click.option(
    "--transcript",
    is_flag=True,
    help="Render transcript.md, the text without timestamps, instead of context.md.",
)
def render_command(context: Path, *, to_stdout: bool, transcript: bool) -> None:
    """Render a context.json (contract 1.0, 1.1 or 2.x) as markdown, written beside it.

    The file is context.md, or transcript.md with --transcript. Nothing is requested, decoded or sent to an LLM.
    edited.md is not rendered here, because context.json does not hold the edit: `run --edited` writes it beside
    context.json, and keeps it in line with every later run and speaker rename; read it from that folder.
    """
    try:
        document = load_document(context)
    except ContractError as exc:
        raise click.ClickException(redact(str(exc))) from exc
    markdown = render_transcript(document) if transcript else render_markdown(document)
    if to_stdout:
        click.echo(markdown, nl=False)
        return
    target = context.with_name(TRANSCRIPT_MD) if transcript else context.with_suffix(".md")
    atomic.write_text(target, markdown)
    click.echo(redact(str(target)))
