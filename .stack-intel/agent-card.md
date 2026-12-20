## Which tool answers what

- Protocol implementers: `protocol_implementers`.
- Docs and agent files vs code: `uvx -p 3.14 'stack-intel[locked]@latest' doc-check`.
- Docs a change touches: `uvx -p 3.14 'stack-intel[locked]@latest' doc-impact`.
- Definitions, references, callers (Python, repository files): `symbol_resolve`, `symbol_refs`. Rename impact, types, errors, other languages, installed packages: LSP.
- Known identifier or literal: `rg`.
