# Sample assessment rules

Counting organisms in an image does not tell you whether water is healthy. The
assessment module exists to make that boundary explicit rather than to blur it.

## Two kinds of rule

**Observation rules** describe what is in the image — the unknown fraction, the
presence of a morphotype, the mean confidence. They are enabled by default
because they restate measurements.

**Environmental rules** draw conclusions involving water parameters. They
require environmental data *and* an enabled rule that someone has validated.
The rules shipped in `data/assessment_rules.json` are **disabled** and carry
`"validated_by": null` — they are worked examples of the format, not science.

## Statuses

| Status | Headline |
|---|---|
| `insufficient_data` | "Assessment requires additional environmental parameters." |
| `no_validated_rules` | parameters recorded, but no enabled rule; interpretation left to a marine biologist |
| `no_rule_matched` | rules ran, nothing matched |
| `rule_matched` | matched rules listed with their validator |

Every assessment carries the disclaimer that visual detections and counts are
not a water-quality determination.

## Adding a rule

```json
{
  "id": "example_warm_low_oxygen",
  "enabled": false,
  "severity": "warning",
  "requires": ["temperature_c", "dissolved_oxygen_mgl"],
  "condition": "temperature_c > 28 and dissolved_oxygen_mgl < 4",
  "text": "Warm water with low dissolved oxygen was recorded alongside these counts.",
  "validated_by": null,
  "validated_on": null
}
```

Conditions are evaluated by a restricted AST walker in
`backend/services/assessment.py` — comparisons, boolean operators and the named
variables only. `eval()` is not used, so a rules file cannot execute code.

Set `enabled` to `true` only once `validated_by` names a person or publication
that stands behind the threshold. A rule with an invented cut-off is worse than
no rule, because it looks authoritative in a PDF.

## Available variables

`total`, `identified`, `unknown`, `flagged`, `unknown_fraction`,
`mean_confidence`, `demo_mode`, `count_diatom`, `count_copepod`,
`count_dinoflagellate`, `count_cyanobacteria`, `count_other`, `count_unknown`,
`temperature_c`, `ph`, `salinity_ppt`, `dissolved_oxygen_mgl`, `turbidity_ntu`,
`depth_m`.

Rules listing a parameter in `requires` are skipped, not failed, when that
parameter is missing — and the skip is reported.
