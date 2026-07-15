# UDLC symbolic reasoning foundation

UDLC is a deterministic, inspectable symbolic-agent framework. It combines an
append-only SQLite knowledge store, Z3-backed proofs, causal proposal and
simulation plugins, metacognitive scheduling, dynamic language realization,
and bounded autonomous research.

It is software, not a sentient or living entity. The implementation treats
causal discoveries as hypotheses until validation and exposes proof artifacts
for symbolic conclusions.

## Requirements

- Python 3.10+

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

## Usage

```bash
python interactive_chat.py
python main_loop.py
python task_interface.py "If rain implies wet and rain is true, is wet true?"
```

Configuration lives in `config/udlc.yaml`. Engines are imported at runtime and
can be reloaded with `PluginRegistry.reload_if_changed()`.

## Safety and operational boundaries

- Crawling is disabled by default and obeys robots.txt when enabled.
- Append-only memory prevents application-level updates and deletes.
- Checkpoints are consistent SQLite backups, not substitutes for off-site
  backups.
- “Zero-template” language means responses are composed from semantic
  structures rather than selected from a reply library. Grammar and function
  words necessarily remain encoded.