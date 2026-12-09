# Figure provenance

Add figure files here. For each, record its filename, source data/run,
transformation or plotting procedure, units, and a factual description.
Do not replace an accepted figure description unless its image also changes.

The CLI also needs `info.json`: a list of objects with the exact image `name`
and an evidence-grounded `caption`. Cover every supplied image, for example:

```json
[{"name": "calibration.png", "caption": "Describe the actual supplied figure."}]
```

Keep the list empty when no figures are supplied. Do not invent captions for
missing images; the bridge rejects incomplete or conflicting figure metadata.
