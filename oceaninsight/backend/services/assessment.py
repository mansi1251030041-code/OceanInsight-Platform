"""Sample assessment: transparent, editable rules (data/assessment_rules.json).

* observation rules – workflow notes derived from the detections themselves
  (unknown fraction, morphotypes needing verification, low confidence).
* environmental rules – only evaluated when the sample carries the required
  environmental parameters AND the rule is enabled (validated).  Otherwise the
  assessment says that additional environmental parameters are required.

Conditions are evaluated with a restricted AST evaluator – no eval().
"""
from __future__ import annotations

import ast
import json
import logging
import operator as op
from pathlib import Path

from backend.config import get_settings

log = logging.getLogger("oceaninsight.assessment")

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
_CMP = {ast.Gt: op.gt, ast.GtE: op.ge, ast.Lt: op.lt, ast.LtE: op.le, ast.Eq: op.eq, ast.NotEq: op.ne,
        ast.Is: op.is_, ast.IsNot: op.is_not}
ENV_FIELDS = ["temperature_c", "ph", "salinity_ppt", "dissolved_oxygen_mgl", "turbidity_ntu", "depth_m"]


def _eval(node: ast.AST, env: dict):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(node.id)
        return env[node.id]
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, env) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval(node.operand, env)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for o, comp in zip(node.ops, node.comparators):
            right = _eval(comp, env)
            if left is None or right is None:
                if type(o) not in (ast.Is, ast.IsNot, ast.Eq, ast.NotEq):
                    return False
            if not _CMP[type(o)](left, right):
                return False
            left = right
        return True
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def evaluate_condition(expr: str, env: dict) -> bool:
    try:
        return bool(_eval(ast.parse(expr, mode="eval"), env))
    except Exception as exc:  # noqa: BLE001
        log.warning("Rule condition %r failed: %s", expr, exc)
        return False


def load_rules() -> dict:
    p: Path = get_settings().data_path / "assessment_rules.json"
    if not p.exists():
        return {"version": "none", "observation_rules": [], "environmental_rules": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        log.warning("assessment_rules.json unreadable: %s", exc)
        return {"version": "invalid", "observation_rules": [], "environmental_rules": []}


def assess(counts: dict, mode: str, environmental: dict | None) -> dict:
    rules = load_rules()
    total = int(counts.get("total", 0))
    by_class = counts.get("by_class", {}) or {}
    # With a trained model the labels are its own classes (species, genera). The rules are
    # written for the platform classes, so they read the counts folded into those.
    by_group = counts.get("by_group") or by_class
    env = {
        "total": total,
        "unknown": int(counts.get("unknown", 0)),
        "identified": int(counts.get("identified", 0)),
        "flagged": int(counts.get("flagged", 0)),
        "unknown_fraction": (counts.get("unknown", 0) / total) if total else 0.0,
        "mean_confidence": counts.get("mean_confidence"),
        "demo_mode": mode == "DEMO",
    }
    for cls in ("Diatom", "Copepod", "Dinoflagellate", "Cyanobacteria", "Other", "Unknown"):
        env[f"count_{cls.lower()}"] = int(by_group.get(cls, 0))
    environmental = environmental or {}
    present = [f for f in ENV_FIELDS if environmental.get(f) is not None]
    missing = [f for f in ENV_FIELDS if environmental.get(f) is None]
    env.update({f: environmental.get(f) for f in ENV_FIELDS})

    observations = [
        {"id": r["id"], "severity": r.get("severity", "info"), "text": r["text"]}
        for r in rules.get("observation_rules", [])
        if r.get("enabled") and evaluate_condition(r.get("condition", "False"), env)
    ]
    if mode == "DEMO" and total:
        observations.insert(0, {"id": "demo_mode", "severity": "warning",
                                "text": "Demo mode: labels are provisional morphology-heuristic suggestions, not model predictions."})

    env_rules = rules.get("environmental_rules", [])
    enabled_env = [r for r in env_rules if r.get("enabled")]
    matched = []
    skipped_missing = []
    for r in enabled_env:
        req = r.get("requires", [])
        if any(environmental.get(f) is None for f in req):
            skipped_missing.append(r["id"])
            continue
        if evaluate_condition(r.get("condition", "False"), env):
            matched.append({"id": r["id"], "severity": r.get("severity", "info"), "text": r["text"],
                            "validated_by": r.get("validated_by"), "validated_on": r.get("validated_on")})

    if not present:
        status, headline = "insufficient_data", "Assessment requires additional environmental parameters."
    elif not enabled_env:
        status = "no_validated_rules"
        headline = ("Environmental parameters recorded, but no validated assessment rule is enabled. "
                    "Interpretation should be made by a qualified marine biologist.")
    elif matched:
        status, headline = "rule_matched", "Environmental context recorded (see matched rules)."
    else:
        status, headline = "no_rule_matched", "No enabled environmental rule matched this sample."

    return {
        "status": status, "headline": headline, "rules_version": rules.get("version"),
        "environmental_present": present, "environmental_missing": missing,
        "environmental_conclusions": matched, "rules_skipped_missing_data": skipped_missing,
        "observations": observations,
        "disclaimer": ("Visual detections and counts are not a water-quality determination. "
                       "Conclusions require validated rules, calibrated sampling and expert review."),
    }
