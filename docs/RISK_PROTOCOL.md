# Risk protocol

`ml/config/risk_protocol.json` controls the optional risk layer.

```json
{ "name": "My lab protocol v1", "enabled": true, "low_confidence_threshold": 0.5,
  "class_risk": { "<class name exactly as in classes.json>": "High Risk", "...": "Low Risk" } }
```
* Allowed values: `Low Risk`, `Moderate Risk`, `High Risk`. Anything else is ignored.
* The mapping must come from the dataset's own labels, validated clinical criteria or your project's research protocol. DermAI does not supply clinical thresholds.
* `low_confidence_threshold` only decides when the result is flagged *Requires Clinical Review*.
* With `enabled=false` (the shipped default) the UI shows "Not supported by this dataset/protocol".
