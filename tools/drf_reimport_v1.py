"""Propose corrections from the intact original DRF text PDF and current saved version."""
from collections import Counter
import json

from unified_import_v1 import ImportRefused


def _entries(races):
    return {(race['race_number'], entry['program_number']): (i, j, entry)
            for i, race in enumerate(races) for j, entry in enumerate(race['entries'])}


def _line_key(line):
    return line['past_date'], line['past_track'], line['past_race_number']


def _work_key(work):
    return work['work_date'], work['work_track']


def changes(conn, version, parsed):
    """Return reviewed diffs and row overlays. Preserve manual edits and ambiguous identities."""
    original = json.loads(version['job']['parsed_json'])
    if (parsed['track'], parsed['race_date']) != (original['track'], original['race_date']):
        raise ImportRefused('the extracted track or date differs from the saved import')
    old_entries = _entries(original['races'])
    fresh_entries = _entries(parsed['races'])
    if old_entries.keys() != fresh_entries.keys() or any(
        old[2]['horse_name'].casefold() != fresh_entries[k][2]['horse_name'].casefold()
        for k, old in old_entries.items()
    ):
        raise ImportRefused('the re-extracted race and program roster differs from the saved import')

    initial_flags = {flag['key']: flag for flag in json.loads(version['job']['corrections_json'] or '[]') if flag.get('key')}
    old_races = {r['race_number']: (i, r) for i, r in enumerate(original['races'])}
    fresh_races = {r['race_number']: r for r in parsed['races']}
    diffs, races, entries, lines, workouts = [], {}, {}, {}, {}
    for i, rv in enumerate(version['races']):
        race = rv['race']
        number = race['race_number']
        orig_index, old_race = old_races[number]
        fresh_race = fresh_races[number]
        # Respect manual changes to the header and its original value even after a later version exists.
        reviewed_race = {row[0] for row in conn.execute("""SELECT f.field FROM field_flags f
            JOIN corrections k ON k.job_id = f.job_id WHERE k.corrects_job_id = ?
            AND f.status = 'CORRECTED' AND f.field_key LIKE ?""",
            (version['job']['job_id'], f'race-{i}-%'))}
        for field in ('distance_furlongs', 'distance_text', 'surface', 'race_type', 'conditions', 'purse_usd', 'post_time_raw'):
            value = fresh_race.get(field)
            if (value is not None and race[field] != value and race[field] == old_race.get(field)
                    and f'race-{orig_index}-{field}' not in initial_flags and field not in reviewed_race):
                races.setdefault(race['race_id'], {})[field] = value
                diffs.append(dict(key=f'race-{i}-{field}', record=f'race {number}', field=field, old=race[field], new=value))
        extra = json.loads(race['extra_json'] or '{}')
        for field in ('distance_printed', 'race_class_printed', 'class_code', 'claiming_price_usd',
                      'track_record_time_printed', 'beyer_par_printed'):
            value = fresh_race['extra'].get(field)
            if extra.get(field) != value and extra.get(field) == old_race['extra'].get(field):
                diffs.append(dict(key=f'race-{i}-{field}', record=f'race {number}', field=field,
                                  old=extra.get(field), new=value))
                if value is None:
                    extra.pop(field, None)
                else:
                    extra[field] = value
                races.setdefault(race['race_id'], {})['extra_json'] = json.dumps(extra)
        for j, current in enumerate(rv['entries']):
            slot = (race['race_number'], current['program_number'])
            oi, oj, old = old_entries[slot]
            fresh = fresh_entries[slot][2]
            eid = current['entry_id']
            record = f'race {slot[0]}, program {slot[1]} · {current["horse_name"]}'
            key = f'entry-{i}-{j}'
            old_key = f'entry-{oi}-{oj}'
            reviewed = {r[0] for r in conn.execute("""SELECT f.field FROM field_flags f JOIN entries e USING (entry_id)
                WHERE f.status = 'CORRECTED' AND COALESCE(e.lineage_root_id, e.entry_id) = ?""",
                (current['lineage_root_id'] or eid,))}
            extra = json.loads(current['extra_json'] or '{}')
            for field in ('trainer_name', 'jockey_name', 'weight_lbs', 'sex'):
                new = fresh[field]
                if (new is not None and current[field] == old[field] and current[field] != new
                        and f'{old_key}-{field}' not in initial_flags and field not in reviewed):
                    entries.setdefault(eid, {})[field] = new
                    diffs.append(dict(key=f'{key}-{field}', record=record, field=field, old=current[field], new=new))
            for field in ('trainer_current_printed', 'jockey_current_printed', 'trainer_splits_printed',
                          'age_printed', 'demographics_printed'):
                new = fresh['extra'].get(field)
                if new and extra.get(field) == old['extra'].get(field) and extra.get(field) != new:
                    diffs.append(dict(key=f'{key}-{field}', record=record, field=field, old=extra.get(field), new=new))
                    extra[field] = new
                    entries.setdefault(eid, {})['extra_json'] = json.dumps(extra)

            old_lines = Counter(map(_line_key, old['pp_lines']))
            fresh_lines = Counter(map(_line_key, fresh['pp_lines']))
            by_key = {_line_key(line): line for line in fresh['pp_lines']}
            edited_line_fields = {flag['field'] for k, flag in initial_flags.items() if k.startswith(f'line-{oi}-{oj}-')}
            for row in conn.execute('SELECT * FROM pp_lines WHERE entry_id = ? ORDER BY line_id', (eid,)):
                line_key = _line_key(row)
                if (old_lines[line_key] != 1 or fresh_lines[line_key] != 1
                        or edited_line_fields.intersection(('past_date', 'past_track', 'past_race_number'))):
                    continue
                new_line = by_key[line_key]
                line_record = f'{record} / {line_key[0]} {line_key[1]} race {line_key[2]}'
                detail = json.loads(row['detail_json'] or '{}')
                new_detail = json.loads(new_line['detail_json'])
                for field, metadata in (('official_finish', 'finish_source'), ('speed_figure', 'beyer_printed'),
                                        ('distance_text', None)):
                    if field in edited_line_fields:
                        continue
                    value = new_line[field]
                    if value is not None and row[field] != value:
                        diffs.append(dict(key=f'{key}-line-{row["line_id"]}-{field}', record=line_record, field=field,
                                          old=row[field], new=value))
                        lines.setdefault(row['line_id'], {})[field] = value
                    if metadata and metadata in new_detail and row['line_id'] in lines and field in lines[row['line_id']]:
                        detail[metadata] = new_detail[metadata]
                        lines[row['line_id']]['detail_json'] = json.dumps(detail)
                for field, metadata in (('official_finish', 'finish_printed'), ('speed_figure', 'beyer_printed')):
                    if (field not in edited_line_fields and row[field] is None and new_detail.get(metadata) == '-'
                            and detail.get(metadata) != '-'):
                        detail[metadata] = '-'
                        lines.setdefault(row['line_id'], {})['detail_json'] = json.dumps(detail)
                        diffs.append(dict(key=f'{key}-line-{row["line_id"]}-{metadata}', record=line_record,
                                          field=metadata, old=None, new='DRF printed a dash'))
                roster = new_detail.get('printed_field_size')
                if roster is not None and 'printed_field_size' not in detail:
                    detail['printed_field_size'] = roster
                    lines.setdefault(row['line_id'], {})['detail_json'] = json.dumps(detail)
                    diffs.append(dict(key=f'{key}-line-{row["line_id"]}-printed_field_size', record=line_record,
                                      field='printed_field_size', old=None, new=roster))

            removed = {flag['raw_value'] for k, flag in initial_flags.items()
                       if k.startswith(f'work-{oi}-{oj}-') and flag['field'] == 'removed'}
            current_works = {_work_key(row) for row in conn.execute('SELECT * FROM workouts WHERE entry_id = ?', (eid,))}
            fresh_works = Counter(map(_work_key, fresh['workouts']))
            for work in fresh['workouts']:
                work_key = _work_key(work)
                day, track = work_key
                if work_key in current_works or fresh_works[work_key] != 1 or f'{day} {track}' in removed:
                    continue
                workouts.setdefault(eid, []).append(work)
                label = ' · '.join(str(work[k]) for k in ('work_date', 'work_track', 'distance_text',
                                                         'timing_raw', 'workout_type', 'ranking'))
                diffs.append(dict(key=f'{key}-workout-{day}-{track}', record=record, field='workout', old=None, new=label))
    return diffs, races, entries, lines, workouts
