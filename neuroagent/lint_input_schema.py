#!/usr/bin/env python3
"""Lint a tool input_schema.yml against tool_input_schema.md + the data vocabulary.

PROPOSED REPLACEMENT for Lab/Tools/_schema/lint_input_schema.py. Everything the original
checked is unchanged; this adds the three contract blocks that the tool contract calls for
("input schema, output schema, assumptions, failure modes, example usage, validation tests")
but that the schema format did not yet describe:

  assumptions[]      what must be true of the data for a result to mean anything
  failure_modes[]    how the tool returns a wrong-but-plausible answer, and how to detect it
  validation_tests[] executable checks with a known right answer

Still advisory (exit 0) -- it reports, it does not gate. Two new behaviours worth noting:
a tool with no `failure_modes` is warned about explicitly (silence there is the dangerous
default), and any `covers` entry in validation_tests must name a real assumption or
failure_mode id, so the cross-references cannot rot.

Usage: lint_input_schema.py <input_schema.yml> [...]
"""
import os
import sys

import yaml

SCHEMA_DIR = os.path.dirname(os.path.abspath(__file__))
# data-type vocabulary is the sibling Data/_schema
DATA_VOCAB_CANDIDATES = [
    os.path.normpath(os.path.join(SCHEMA_DIR, "..", "..", "Data", "_schema", "data_types.yml")),
    "/n/holystore01/LABS/kempner_project_e/Lab/Data/_schema/data_types.yml",
]

SEVERITIES = {"low", "medium", "high"}


def load_data_types():
    for p in DATA_VOCAB_CANDIDATES:
        if os.path.exists(p):
            v = yaml.safe_load(open(p))
            return set((v.get("data_types") or {}).keys()), p
    return set(), None


def _lint_assumptions(d, warns):
    """Each assumption needs an id, the statement itself, and what breaks if it does not hold."""
    seen = set()
    for a in d.get("assumptions") or []:
        i = a.get("id")
        if not i:
            warns.append("assumption: missing id")
            continue
        if i in seen:
            warns.append(f"assumption '{i}': duplicate id")
        seen.add(i)
        for k in ("statement", "consequence_if_violated"):
            if not a.get(k):
                warns.append(f"assumption '{i}': missing {k}")
    return seen


def _lint_failure_modes(d, warns):
    """A failure mode is only actionable with a symptom, a detector and a mitigation."""
    if "failure_modes" not in d:
        warns.append("no failure_modes[] -- the contract asks for them, and an unstated failure "
                     "mode is the one an agent will not check for")
        return set()
    seen = set()
    for f in d.get("failure_modes") or []:
        i = f.get("id")
        if not i:
            warns.append("failure_mode: missing id")
            continue
        if i in seen:
            warns.append(f"failure_mode '{i}': duplicate id")
        seen.add(i)
        for k in ("symptom", "detect", "mitigate"):
            if not f.get(k):
                warns.append(f"failure_mode '{i}': missing {k}")
        sev = f.get("severity")
        if sev is None:
            warns.append(f"failure_mode '{i}': missing severity")
        elif sev not in SEVERITIES:
            warns.append(f"failure_mode '{i}': severity '{sev}' not in {sorted(SEVERITIES)}")
    return seen


def _lint_validation_tests(d, warns, known_ids):
    """Every declared test needs something runnable and a stated assertion."""
    if "validation_tests" not in d:
        warns.append("no validation_tests[] -- nothing declares how to check this tool's output")
        return
    seen = set()
    for t in d.get("validation_tests") or []:
        i = t.get("id")
        if not i:
            warns.append("validation_test: missing id")
            continue
        if i in seen:
            warns.append(f"validation_test '{i}': duplicate id")
        seen.add(i)
        if not t.get("command"):
            warns.append(f"validation_test '{i}': missing command")
        if not (t.get("asserts") or t.get("description")):
            warns.append(f"validation_test '{i}': needs `asserts` (what must hold) or `description`")
        for ref in t.get("covers") or []:
            if ref not in known_ids:
                warns.append(f"validation_test '{i}': covers '{ref}', which is not a known "
                             f"assumption or failure_mode id")


def lint(path):
    warns = []
    allowed_types, vocab_path = load_data_types()
    if not allowed_types:
        warns.append("could not locate Data/_schema/data_types.yml (data-type check skipped)")
    d = yaml.safe_load(open(path))

    if d.get("schema_version") is None:
        warns.append("missing schema_version")
    tool = d.get("tool") or {}
    for k in ("id", "kind"):
        if not tool.get(k):
            warns.append(f"tool.{k} missing")
    if tool.get("kind") not in (None, "cli_slurm", "cli", "library"):
        warns.append(f"tool.kind '{tool.get('kind')}' not in {{cli_slurm,cli,library}}")
    if not d.get("entry"):
        warns.append("missing entry")

    inputs = d.get("inputs") or []
    if not inputs:
        warns.append("no inputs[] defined")
    for i in inputs:
        n = i.get("name")
        dt = i.get("data_type")
        if not dt:
            warns.append(f"input '{n}': missing data_type")
        elif allowed_types and dt not in allowed_types:
            warns.append(f"input '{n}': data_type '{dt}' not in data_types.yml")
        if not i.get("bind"):
            warns.append(f"input '{n}': missing bind")

    for p in d.get("parameters") or []:
        n = p.get("name")
        if not p.get("bind"):
            warns.append(f"parameter '{n}': missing bind")
        if p.get("type") == "enum" and not p.get("values"):
            warns.append(f"parameter '{n}': enum without values")

    # contract blocks
    ids = _lint_assumptions(d, warns) | _lint_failure_modes(d, warns)
    _lint_validation_tests(d, warns, ids)

    return warns


def main():
    if len(sys.argv) < 2:
        print("usage: lint_input_schema.py <input_schema.yml> [...]")
        sys.exit(2)
    for p in sys.argv[1:]:
        w = lint(p)
        print(f"== {p}: {'OK' if not w else f'{len(w)} warning(s)'} ==")
        for x in w:
            print(f"  WARN: {x}")
    sys.exit(0)


if __name__ == "__main__":
    main()
