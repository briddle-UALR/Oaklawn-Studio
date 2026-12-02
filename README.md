# Oaklawn Studio 3.4

Oaklawn Studio is a local, noncommercial academic application for horse-racing data and win-probability research. It imports racing forms and official results, searches historical runner records, and generates reports with model-based explanations for eligible cards.

## Install and launch

Install 64-bit Python 3.11 with the Windows Python launcher. Open PowerShell in your local checkout and run:

```powershell
.\start_oaklawn.ps1
```

The launcher creates a local virtual environment on first use, checks the server, and opens [Studio](http://127.0.0.1:8501). Run it again to reopen the existing instance. Use -Port 8502 to launch a separate checkout while port 8501 is occupied. If startup fails, inspect the logs under `%LOCALAPPDATA%\OaklawnTabNet\logs`.

The core environment handles XML, text PDFs, CSV and supported saved Oaklawn HTML. `requirements-ocr.txt` adds optional scanned-form and image import. `requirements-legacy-research.txt` reproduces earlier TabNet studies.

## Use Studio

1. **Import Data** takes an original race card or result file. Studio identifies the format, track and date. Review the information Studio asks you to confirm. Duplicate source files are recognized by their bytes.
2. **Race Database** searches by horse, track name or code, race number and date range. Open a linked horse to see its registered Equibase history.
3. **Predictions** takes a positioned DRF PDF or an eligible Equibase pre-race XML. Open the card and select **Generate Predictions**. CatBoost 17 is recommended for compatible cards. CatBoost 14 is the odds-free comparison. Personal Academic Research is the default.
4. Read the daily report with per-race probabilities and model contributions. Studio saves eligible reports automatically. Download a derived CSV or print a report from Predictions.
5. After the races, import the original official result chart through **Import Data**. **Prediction history** shows completed results and pending matches. **Model Lab** shows saved validation metrics and archived research comparisons.

The source release runs without private files. To enable historical search or trained scoring, configure the separately held [research data and models](docs/databases.md). See [supported imports](docs/collection.md) for accepted file layouts.

## Research

Users are responsible for obtaining and complying with applicable data-use permissions for the racing forms, datasets, and reports they use with Studio.

Chronological validation used Equibase 2023 cards. Independent DRF predictive accuracy is still being evaluated. See the [research and reproducibility guide](docs/RESEARCH.md) for the original data-use scope, frozen contracts and validation results.
