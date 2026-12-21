#!/usr/bin/env python3
"""Validate registry.json against schema.json (stdlib only) and print a summary.

Implements the JSON Schema subset used by schema.json: type (incl. null unions),
required, additionalProperties (bool or schema), properties, items, enum,
pattern, minLength, minItems, minimum, maximum, format=date, $ref to #/$defs/*.
Also enforces registry invariants: unique ids; no entry may claim a verdict
weaker than its scores support (cross-family Dice192 >= 0.2 must use the
dice-leg-crossed verdict unless letterforms+phase also pass, which would not
be a negative at all).
"""
import json, re, sys
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
errors = []

def check(inst, schema, root, path="$"):
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return check(inst, root["$defs"][name], root, path)
    types = schema.get("type")
    if types:
        types = [types] if isinstance(types, str) else types
        ok = any(
            (t == "null" and inst is None) or
            (t == "object" and isinstance(inst, dict)) or
            (t == "array" and isinstance(inst, list)) or
            (t == "string" and isinstance(inst, str)) or
            (t == "boolean" and isinstance(inst, bool)) or
            (t == "number" and isinstance(inst, (int, float)) and not isinstance(inst, bool))
            for t in types)
        if not ok:
            errors.append(f"{path}: expected type {types}, got {type(inst).__name__} ({inst!r:.80})")
            return
    if "enum" in schema and inst not in schema["enum"]:
        errors.append(f"{path}: {inst!r} not in enum {schema['enum']}")
    if isinstance(inst, str):
        if len(inst) < schema.get("minLength", 0):
            errors.append(f"{path}: string shorter than minLength")
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            errors.append(f"{path}: {inst!r} does not match {schema['pattern']}")
        if schema.get("format") == "date":
            try: date.fromisoformat(inst)
            except ValueError: errors.append(f"{path}: {inst!r} is not an ISO date")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errors.append(f"{path}: {inst} < minimum {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            errors.append(f"{path}: {inst} > maximum {schema['maximum']}")
    if isinstance(inst, list):
        if len(inst) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than minItems")
        if "items" in schema:
            for i, v in enumerate(inst):
                check(v, schema["items"], root, f"{path}[{i}]")
    if isinstance(inst, dict):
        for k in schema.get("required", []):
            if k not in inst:
                errors.append(f"{path}: missing required key {k!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in inst.items():
            if k in props:
                check(v, props[k], root, f"{path}.{k}")
            elif addl is False:
                errors.append(f"{path}: unexpected key {k!r}")
            elif isinstance(addl, dict):
                check(v, addl, root, f"{path}.{k}")

def main():
    reg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "registry.json"
    schema = json.loads((HERE / "schema.json").read_text())
    reg = json.loads(reg_path.read_text())
    check(reg, schema, schema)
    entries = reg.get("entries", [])
    ids = [e.get("id") for e in entries]
    for dup, n in Counter(ids).items():
        if n > 1: errors.append(f"duplicate entry id: {dup}")
    for e in entries:
        s = e.get("scores", {})
        cross = s.get("cross_family_dice192_max")
        if cross is not None and cross >= 0.2 and e.get("verdict") == "negative":
            errors.append(f"{e.get('id')}: cross-family Dice192 {cross} >= 0.2 but verdict is plain 'negative'")
        if s.get("letterforms_observed") and e.get("verdict", "").startswith("negative"):
            errors.append(f"{e.get('id')}: letterforms observed but verdict is negative — re-examine")
        pairs = s.get("dice192_pairs", {})
        if cross is not None and pairs and cross > max(pairs.values()) + 1e-9 and \
           "gpu_recheck_dice192_s43_vs_reader_v4" not in s:
            errors.append(f"{e.get('id')}: cross_family_dice192_max exceeds all recorded pairs")
    if errors:
        print(f"INVALID: {len(errors)} error(s)")
        for e in errors: print(" -", e)
        return 1
    print(f"VALID: {reg_path.name} conforms to schema.json")
    print(f"Entries: {len(entries)}")
    print("By scroll:")
    for k, n in sorted(Counter(e['scroll'] for e in entries).items()):
        print(f"  {k}: {n}")
    print("By verdict:")
    for k, n in sorted(Counter(e['verdict'] for e in entries).items()):
        print(f"  {k}: {n}")
    nulls = Counter()
    for e in entries:
        for k, v in e["scores"].items():
            if v is None: nulls[k] += 1
        if e["control_gate"]["passed"] is None: nulls["control_gate.passed"] += 1
    print("Null (unmeasured, never invented) fields:")
    for k, n in sorted(nulls.items()):
        print(f"  {k}: {n}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
