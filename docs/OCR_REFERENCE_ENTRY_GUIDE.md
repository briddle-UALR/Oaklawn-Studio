# Entering OCR reference values for a DRF page

This guide explains how to record **checked reference values** from a Daily Racing Form past-performance page, so the
offline harness (`tools/ocr_validation_v1.py`) can measure how well the Studio's current OCR reads that page.
- **Template:** `docs/OCR_REFERENCE_TEMPLATE.csv`. Its rows are invented examples; delete them before use.
- **Background:** `tools/ocr_validation_v1.py` and its tests describe what the harness measures.

## 1. Keep everything private and outside the project
DRF pages are licensed ("Copyright Daily Racing Form LLC and Equibase Company LLC"). The page, the values you type from
it, and the reports **never go into the project folder or Git**. The harness refuses files inside the project.

Recommended places:
- **Pages:** `%LOCALAPPDATA%\OaklawnTabNet\dev\private_fixtures\ocr_pages\` (one file per page; PNG, JPG or PDF)
- **References:** `%LOCALAPPDATA%\OaklawnTabNet\dev\private_fixtures\ocr_references\references.csv`
- **Reports:** a new folder each run, for example `%LOCALAPPDATA%\OaklawnTabNet\dev\ocr_reports\2026-11-01\`

## 2. Identify the page
1. Copy the template to the references folder, then delete the example rows.
2. Get the page file's SHA-256, then put it in `document_sha256` on every row for that page. The harness checks that the file
   you supply is exactly this one. In PowerShell:

   `Get-FileHash -Algorithm SHA256 <page file>`
3. `page_id`: your own short label, for example `BEL-2011-05-06-R8-p1`.
4. `page_number`: 1 for a single page.
5. `source_kind`: `REAL_PAGE` for a real DRF page; `SYNTHETIC` only for invented test pages.

## 3. Identify the race and the horse, never by name
- **The race:** `track`, `race_date` and `race_number`, as printed in the page header.
  - Track: the code, for example `BEL`.
  - Date: `YYYY-MM-DD`, or as printed, `5/6/2011`.
- **The horse:** `entry_position` is the position of its block within the race, in reading order (1 = the first horse
  block of the race on the page, then down the column).
  - Count every horse block, including scratched ones, exactly as they appear.
- **`program_number`:** only if the page **prints** one for the horse; otherwise leave it empty. Never invent one.
- Horse names are **never** used to match: two horses with the same printed name stay two rows with different positions.
- **Running lines and workouts:** also fill `line_date` with the printed date of that line (for example `09Apr11` or
  `2011-04-09`).
  - The date must be **before** the race date: results of the race itself or later races never belong on this sheet.

## 4. One row per field
| `record` | `field` you may check |
|---|---|
| `race` | `distance_text`, `race_type`, `purse_usd` |
| `entry` | `horse_name`, `program_number`, `post_position`, `jockey_name`, `trainer_name`, `weight_lbs`, `morning_line`, `sire`, `dam` |
| `running_line` | `past_track`, `past_race_number`, `distance_text`, `speed_figure`, `official_finish`, `odds_raw` |
| `workout` | `work_track`, `distance_text`, `timing_raw`, `ranking` |

You don't need every field. Check the ones you can read reliably; the report shows how many rows each result rests on.

## 5. The value
- **`value`:** type **exactly what is printed**: spelling, abbreviations, punctuation and fractions as on the page.
  - Don't correct the page, convert units or fill gaps from memory or other sources.
- **`value_status`:**
  - `VALUE`: the page prints a value (type it in `value`).
  - `BLANK`: the page leaves this field empty (leave `value` empty). The harness then checks that OCR did not invent one.
  - `UNREADABLE`: you cannot read it either (leave `value` empty). Such rows are excluded from accuracy and only counted.
- **`printed_or_derived`:** `PRINTED` when you typed what the page shows; `DERIVED` only when you had to convert it (for
  example a printed date turned into `YYYY-MM-DD`). Derived rows are counted separately.

## 6. Checking (what makes a row count)
- **`reference_status`:**
  - `CHECKED`: the value was checked against the printed page, ideally by a second person or a second careful pass.
  - `UNCHECKED`: not checked yet. These rows are **never measured**, only counted.
- **`checked_by`:** a name or initials (required for CHECKED).
- **`check_method`:** how it was checked, for example `second reviewer against the printed page` (required for CHECKED).
- **Never copy values from the Studio's own OCR output into the sheet.** OCR output is not ground truth.

## 7. Run the harness (offline)
```
python tools/ocr_validation_v1.py --references "<references.csv>" --page "<page1.png>" --page "<page2.png>" --out "<new report folder>"
```
- **Output:**
  - prints a summary
  - with `--out`, writes `report.json` and `report.md` to a new folder (never overwriting)
  - reports contain counts and redacted value shapes only (letters as `a`/`A`, digits as `9`), never the printed values
- **Benchmark threshold:** fewer than **three** real, CHECKED pages gives **REAL OCR BENCHMARK PENDING**, and no
  real-world accuracy is claimed.

## 8. Reading the report
- **Exact match:** OCR text identical to your value.
- **Normalized match:** equal after documented normalization: letter case, spacing, the characters `. , '`, and number
  formats (`$25,000` = `25000`).
  - The report lists how many matches **needed** normalization, so normalization cannot hide errors.
  - It never maps a letter to a digit (`O`/`0` stay different).
- **Incorrect:** OCR gave a different value. "Unflagged" means OCR did not mark it for review: the most important number
  to keep at 0.
- **Missing:**
  - OCR gave no value; "flagged (abstained)" means it said it could not read it
  - **coverage** is the share of your values OCR gave any value for
- **Match failures:** the race, the horse block (by position) or the dated line was not found in the extraction.
  - The current engine does not extract program numbers, so horses are matched by block position.
  - A dropped or extra block shows up here, or as wrong names, never as a silent match.
- **Later information on the pre-race card** must be 0.
