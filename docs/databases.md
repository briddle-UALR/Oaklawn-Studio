# Local data and artifacts

The source release starts with an empty local workspace. Obtain racing forms, official results and research inputs through the original providers or the academic custodian under the applicable terms. The repository includes no copies or download automation.

## Equibase database

Ask the academic custodian for the authorized Equibase research database prepared for Studio. In PowerShell, point to your existing copy before launching:

```powershell
$env:OAKLAWN_EQUIBASE_DB = 'D:\Research\equibase_2023.sqlite3'
.\start_oaklawn.ps1
```

Studio opens it read-only. Without the database, file imports still work, but Equibase historical search and full-history research views are limited. A freshly imported card does not replace the historical database.

## Frozen model bundles

For trained pre-race scoring, obtain the original frozen bundle from the academic custodian and restore it intact under:

```text
%LOCALAPPDATA%\OaklawnTabNet\v2_development\models\v215c_reduced_form_freeze\
```

Keep the original FROZEN.json, fold files and associated preprocessing and validation artifacts together. Studio verifies the manifest, selected model and pinned code before scoring. The reduced prospective models do not need the historical database for compatible printed-form inference. Other research panels use their original local bundles under the same models directory. OAKLAWN_V2_FROZEN_DIR and OAKLAWN_V2_VIEW_DIR can select the separate full-history research freeze and view. See the [freeze and validation records](RESEARCH.md).

## Local application records

| Store | Default location beneath %LOCALAPPDATA%\OaklawnTabNet |
|---|---|
| Racing forms, results and corrections | dev/unified_import/ (override with OAKLAWN_IMPORT_DEV_DIR) |
| Sealed predictions and written reports | v2_development/research_records/ |
| Archived academic evidence | v2_development/evidence/ |

Back up these stores separately and keep them outside the checkout. Imports preserve source bytes and corrections. Official results are evaluated against saved predictions without altering the original probabilities. Archived provider permission records are retained locally for provenance and are outside the current application workflow.
