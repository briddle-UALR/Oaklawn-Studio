# Oaklawn Studio architecture

- `web/app.py` serves the six Studio sections, coordinates imports and enforces CSRF checks. Jinja templates and local CSS and JavaScript provide the interface.
- `tools/unified_import_v1.py` detects documents, validates and saves imports, and preserves source bytes and correction history. Its adapters reuse Equibase, DRF, official chart, CSV and saved-page parsers.
- `web/data_access.py`, `web/track_registry.py` and `web/horse_history.py` implement read-only historical search, track aliases and registered horse history.
- `web/prospective_form.py` checks the pre-race cutoff, published roster, feature support and frozen model integrity before loading CatBoost. `web/race_day_analysis.py` describes actual model contributions. `web/prediction_history.py` reconciles official results with sealed predictions.
- Academic experiments retain admission and training gates. The runtime serves saved research evidence and loads scorers when requested.

See [data locations](databases.md), [imports](collection.md) and the [research and reproducibility guide](RESEARCH.md).
