"""As-of-date horse/jockey/trainer histories for non-leaky race models.

Fields are calculated from COMPLETED races dated STRICTLY EARLIER than the
race being scored. Same-date race results are excluded throughout, including
jockey and trainer histories. No race outcomes, final odds, or final times for
the TARGET race ever enter the model feature matrix.

Horse identity (docs/MODEL_IDENTITY_FIX_PHASE1_REPORT.md, ..._PHASE2_REPORT.md): a horse's earlier
starts are linked ONLY by a verified registration ID: a `registration_id` with an `identity_source`
in VERIFIED_IDENTITY_SOURCES AND the provenance that source requires (identity_provenance_problems).
`history_known` = 1 means the identity is verified; it does NOT mean the horse's full career is in
the data (starts before the available window are not counted). Every other runner gets a source-scoped identity that is unique to
its own race entry, so it never links to any other record; its horse-history features are NaN
(unknown, not zero starts) and `history_known` is 0. Names (normalised or not, with or without
foaling year or sex) are never used to link horse histories. Jockey and trainer statistics are
unchanged in this phase and still key on names.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

MODEL_FEATURES = [
    'post_position', 'distance_furlongs', 'days_since_last',
    'past_starts', 'past_wins', 'career_win_pct', 'last_finish',
    'avg_finish_last_3', 'surface_starts', 'surface_win_pct',
    'jockey_starts', 'jockey_win_pct', 'trainer_starts', 'trainer_win_pct',
    'is_dirt', 'is_turf', 'is_synthetic',
    'history_known',   # 1 = verified registration ID, 0 = identity unverified, horse history unknown
]
# Horse-history features: NaN whenever the runner's identity is not a verified registration ID.
HORSE_HISTORY_FEATURES = ['days_since_last', 'past_starts', 'past_wins', 'career_win_pct', 'last_finish',
                          'avg_finish_last_3', 'surface_starts', 'surface_win_pct']
# A populated registration_id is trusted only with one of these provenance values (Equibase PP card,
# a chart entry linked to the same race's PP card, or a separately approved identity mapping).
VERIFIED_IDENTITY_SOURCES = frozenset({'PP_CARD', 'PP_PROGRAM_AND_NAME', 'PP_NAME_UNIQUE_IN_RACE', 'VERIFIED_MAPPING'})
# A label alone is not proof (phase 2): each source must arrive with the provenance that produced it.
EQUIBASE_CARD_SOURCES = frozenset({'PP_CARD', 'PP_PROGRAM_AND_NAME', 'PP_NAME_UNIQUE_IN_RACE'})
CHART_LINK_SOURCES = frozenset({'PP_PROGRAM_AND_NAME', 'PP_NAME_UNIQUE_IN_RACE'})   # need horse_entry_links LINKED
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    return str(value).strip()


def identity_provenance_problems(row: dict) -> list[str]:
    """Why a row's registration ID cannot be trusted ([] = verified).

    PP-card sources need source=EQUIBASE and the SHA-256 of the archive the card came from; IDs copied
    onto a chart entry also need identity_link_status=LINKED (the 28 UNRESOLVED/REGISTRATION_ID_DISAGREES
    chart rows in equibase_2023.sqlite3 still carry an ID); VERIFIED_MAPPING needs a named reviewer and
    an approval time. These fields are written by the (future) staging builder from the production
    link tables; a caller cannot obtain REG: identity with the label alone."""
    reg, src = _text(row.get('registration_id')), _text(row.get('identity_source')).upper()
    if not reg:
        return ['no registration_id']
    if src not in VERIFIED_IDENTITY_SOURCES:
        return [f'identity_source {src or "missing"} is not a verified source']
    problems = []
    if src in EQUIBASE_CARD_SOURCES:
        if _text(row.get('source')).upper() != 'EQUIBASE':
            problems.append('PP-card identity without source=EQUIBASE')
        if not _SHA256.match(_text(row.get('source_sha256')).lower()):
            problems.append('PP-card identity without the source archive SHA-256')
        if src in CHART_LINK_SOURCES and _text(row.get('identity_link_status')).upper() != 'LINKED':
            problems.append('chart identity link is not LINKED')
    if src == 'VERIFIED_MAPPING' and not (_text(row.get('identity_reviewer')) and _text(row.get('identity_approved_utc'))):
        problems.append('mapping without a named reviewer and approval time')
    return problems


def identity_key(row: dict, record: str) -> str:
    """'REG:<id>' for a verified registration ID, otherwise 'SRC:...' unique to this race entry.

    `record` distinguishes entries within one race when no program/post number exists; it is a row
    position, never a name, so source-scoped identities cannot collide across races."""
    reg = _text(row.get('registration_id'))
    if not identity_provenance_problems(row):
        return 'REG:' + reg
    entry = _text(row.get('program_number')) or _text(row.get('post_position')) or record
    return ':'.join(('SRC', _text(row.get('source')) or 'ROW', _text(row.get('race_date')), _text(row.get('track')),
                     _text(row.get('race_number')), entry, record))


def _assign_identities(frame: pd.DataFrame) -> pd.DataFrame:
    """Add `_identity` and `_history_known`. A registration ID listed twice in one race is ambiguous:
    both rows fall back to their source-scoped identity (unknown history)."""
    frame = frame.copy()
    frame['_identity'] = [identity_key(r, f'row{i}') for i, r in zip(frame.index, frame.to_dict('records'))]
    race = frame[['race_date', 'track', 'race_number']].astype(str).agg('|'.join, axis=1)
    reg = frame['_identity'].str.startswith('REG:')
    dup = reg & frame.assign(_race=race).duplicated(subset=['_race', '_identity'], keep=False)
    if dup.any():
        frame.loc[dup, '_identity'] = [identity_key({**r, 'registration_id': ''}, f'row{i}')
                                       for i, r in zip(frame.index[dup], frame[dup].to_dict('records'))]
    frame['_history_known'] = frame['_identity'].str.startswith('REG:').astype(int)
    return frame


def horse_key(name: object) -> str:
    """Conservative formatting normalization; not an animal identity resolver."""
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]+', ' ', str(name or '').casefold())).strip()


def person_key(name: object) -> str:
    return horse_key(name)


def _surface(value: object) -> str:
    s = str(value or '').casefold()
    if 'dirt' in s: return 'Dirt'
    if 'turf' in s or 'grass' in s: return 'Turf'
    if 'synthetic' in s or 'all weather' in s: return 'Synthetic'
    return ''


def _prepare(history: pd.DataFrame) -> pd.DataFrame:
    from horse_aliases import apply_aliases
    history = apply_aliases(history.copy())
    if history.empty:
        return history
    required = ['race_date', 'track', 'race_number', 'horse', 'finish_position',
                'post_position', 'distance_furlongs', 'surface', 'jockey', 'trainer']
    for col in required:
        if col not in history:
            history[col] = np.nan
    history['_date'] = pd.to_datetime(history['race_date'], errors='coerce')
    history = _assign_identities(history)            # identity never comes from the horse name
    history['_jockey'] = history['jockey'].map(person_key)
    history['_trainer'] = history['trainer'].map(person_key)
    history['_surface'] = history['surface'].map(_surface)
    for col in ['finish_position', 'post_position', 'distance_furlongs']:
        history[col] = pd.to_numeric(history[col], errors='coerce')
    history = history.dropna(subset=['_date', 'finish_position'])
    has_name = history['horse'].map(horse_key) != ''  # a runner row needs a name; it is not a join key
    history = history[has_name & (history['finish_position'] >= 1)]
    return history.sort_values(['_date', 'track', 'race_number', 'horse']).reset_index(drop=True)


def _features_for(r: dict, prior: pd.DataFrame, identity: str) -> dict[str, float]:
    date = pd.to_datetime(r['race_date'], errors='coerce')
    prior = prior[prior['_date'] < date]
    known = identity.startswith('REG:')
    h = prior[prior['_identity'] == identity] if known else prior.iloc[0:0]
    s = _surface(r.get('surface'))
    hs = h[h['_surface'] == s] if s else h.iloc[0:0]
    jkey = person_key(r.get('jockey'))
    tkey = person_key(r.get('trainer'))
    j = prior[prior['_jockey'] == jkey] if jkey else prior.iloc[0:0]
    t = prior[prior['_trainer'] == tkey] if tkey else prior.iloc[0:0]
    # Last three starts are chronological, with latest at the end.
    h = h.sort_values(['_date', 'race_number'])
    last_3 = h.tail(3)
    def win_pct(x):
        return float((x['finish_position'] == 1).mean()) if len(x) else np.nan
    def has_float(v):
        try: return float(v) if pd.notna(v) else np.nan
        except (TypeError, ValueError): return np.nan
    days = (date - h.iloc[-1]['_date']).days if len(h) and pd.notna(date) else np.nan
    out = {
        'post_position': has_float(r.get('post_position')),
        'distance_furlongs': has_float(r.get('distance_furlongs')),
        'days_since_last': float(days) if pd.notna(days) else np.nan,
        'past_starts': float(len(h)),
        'past_wins': float((h['finish_position'] == 1).sum()),
        'career_win_pct': win_pct(h),
        'last_finish': float(h.iloc[-1]['finish_position']) if len(h) else np.nan,
        'avg_finish_last_3': float(last_3['finish_position'].mean()) if len(last_3) else np.nan,
        'surface_starts': float(len(hs)),
        'surface_win_pct': win_pct(hs),
        'jockey_starts': float(len(j)),
        'jockey_win_pct': win_pct(j),
        'trainer_starts': float(len(t)),
        'trainer_win_pct': win_pct(t),
        'is_dirt': float(s == 'Dirt'),
        'is_turf': float(s == 'Turf'),
        'is_synthetic': float(s == 'Synthetic'),
        'history_known': float(known),
    }
    if not known:   # unverified identity: horse history is unknown, never zero starts
        out.update({k: np.nan for k in HORSE_HISTORY_FEATURES})
    return out


def build_training_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Build training rows in O(N) expected time using daily running stats.

    Accumulators are updated AFTER processing every race on the date. No same-day
    jockey/trainer wins can enter the feature row for another race that date.
    """
    from collections import deque
    df = _prepare(history)
    if df.empty:
        return pd.DataFrame(columns=['race_date','track','race_number','horse','won'] + MODEL_FEATURES)
    hstats = {}   # verified identity (REG:) -> cumulative only PREVIOUS dates; never keyed by name
    jstats = {}   # jockey -> starts, wins
    tstats = {}   # trainer -> starts, wins
    out = []
    for date, today in df.groupby('_date', sort=True):
        dayrows = today.to_dict('records')
        for row in dayrows:
            hk=row['_identity']; jk=row['_jockey']; tk=row['_trainer']
            known=bool(row['_history_known'])
            horse=hstats.get(hk) if known else None
            jj=jstats.get(jk) if jk else None
            tt=tstats.get(tk) if tk else None
            surf=row['_surface']
            ss=horse['surface'].get(surf) if horse and surf else None
            def ratio(x):
                return float(x['wins']/x['starts']) if x and x['starts'] else np.nan
            features={
                'post_position': float(row['post_position']) if pd.notna(row['post_position']) else np.nan,
                'distance_furlongs': float(row['distance_furlongs']) if pd.notna(row['distance_furlongs']) else np.nan,
                'days_since_last': float((date - horse['date']).days) if horse else np.nan,
                'past_starts': float(horse['starts']) if horse else 0.0,
                'past_wins': float(horse['wins']) if horse else 0.0,
                'career_win_pct': ratio(horse),
                'last_finish': float(horse['last_finish']) if horse else np.nan,
                'avg_finish_last_3': float(np.mean(horse['last3'])) if horse else np.nan,
                'surface_starts': float(ss['starts']) if ss else 0.0,
                'surface_win_pct': ratio(ss),
                'jockey_starts': float(jj['starts']) if jj else 0.0,
                'jockey_win_pct': ratio(jj),
                'trainer_starts': float(tt['starts']) if tt else 0.0,
                'trainer_win_pct': ratio(tt),
                'is_dirt': float(surf=='Dirt'),
                'is_turf': float(surf=='Turf'),
                'is_synthetic':float(surf=='Synthetic'),
                'history_known':float(known),
            }
            if not known:   # unverified identity: horse history is unknown, never zero starts
                features.update({k: np.nan for k in HORSE_HISTORY_FEATURES})
            out.append(dict(race_date=str(date.date()),track=str(row['track']),
                            race_number=int(row['race_number']),horse=str(row['horse']),identity=hk,
                            won=int(row['finish_position']==1),final_odds=row.get('final_odds',np.nan),**features))
        for row in dayrows:
            hk=row['_identity']; jk=row['_jockey']; tk=row['_trainer']; surf=row['_surface']
            won=int(row['finish_position']==1)
            if row['_history_known']:   # only verified identities accumulate a horse history
                if hk not in hstats:
                    hstats[hk]=dict(starts=0,wins=0,date=None,last_finish=None,last3=deque(maxlen=3),surface={})
                horse=hstats[hk]
                horse['starts']+=1;horse['wins']+=won
                horse['last_finish']=float(row['finish_position'])
                horse['date']=date
                horse['last3'].append(float(row['finish_position']))
                if surf:
                    if surf not in horse['surface']:horse['surface'][surf]=dict(starts=0,wins=0)
                    horse['surface'][surf]['starts']+=1
                    horse['surface'][surf]['wins']+=won
            for key,table in [(jk,jstats),(tk,tstats)]:
                if key:
                    if key not in table:table[key]=dict(starts=0,wins=0)
                    table[key]['starts']+=1;table[key]['wins']+=won
    return pd.DataFrame(out)


def features_for_card(card: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    from horse_aliases import apply_aliases
    prior = _prepare(history)
    if prior.empty:
        prior = pd.DataFrame(columns=['_date', '_identity', '_surface', '_jockey', '_trainer',
                                      'finish_position', 'race_number'])
    card = apply_aliases(card).reset_index(drop=True)
    for col in ('race_date', 'track', 'race_number'):
        if col not in card:
            card[col] = np.nan
    identities = _assign_identities(card)['_identity']
    output = []
    for row, identity in zip(card.to_dict('records'), identities):
        dt = pd.to_datetime(row.get('race_date'), errors='coerce')
        if pd.isna(dt):
            raise ValueError('Every predicted horse needs a valid race date.')
        output.append(_features_for(row, prior, identity))
    return pd.DataFrame(output, columns=MODEL_FEATURES)


def group_races(df: pd.DataFrame):
    return df.groupby(['race_date','track','race_number'], sort=False, dropna=False)


def quality_report(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(columns=['Severity', 'Issue','Affected rows'])
    issues=[]
    def add(level, name, mask):
        n=int(mask.sum())
        if n: issues.append({'Severity':level, 'Issue':name, 'Affected rows':n})
    d=history
    race_id=['race_date','track','race_number']
    add('Error','Missing race/horse identifier',d[race_id+['horse']].isna().any(axis=1))
    add('Error','Missing finishing position',pd.to_numeric(d['finish_position'],errors='coerce').isna())
    add('Warning','Unknown jockey',d['jockey'].isna() | d['jockey'].astype(str).str.strip().eq(''))
    add('Warning','Unknown trainer',d['trainer'].isna() | d['trainer'].astype(str).str.strip().eq(''))
    add('Warning','Missing post position',pd.to_numeric(d['post_position'],errors='coerce').isna())
    add('Warning','Missing distance',pd.to_numeric(d['distance_furlongs'],errors='coerce').isna())
    add('Warning','Unknown surface',~d['surface'].map(_surface).isin(['Dirt','Turf','Synthetic']))
    keys=d[race_id+['horse']].fillna('').astype(str)
    add('Error','Duplicate horse in race',keys.duplicated(keep=False))
    add('Warning','Race only has one recorded starter', d.groupby(race_id,dropna=False)['horse'].transform('size').eq(1))
    dates=pd.to_datetime(d['race_date'],errors='coerce')
    add('Error','Invalid racing date',dates.isna())
    today=pd.Timestamp.today().normalize()
    add('Warning','Race date is in the future',dates.gt(today))
    return pd.DataFrame(issues, columns=['Severity','Issue','Affected rows'])


def horse_profile(history: pd.DataFrame, name: str) -> pd.DataFrame:
    if history.empty:return history.copy()
    return history[history['horse'].map(horse_key) == horse_key(name)].sort_values('race_date',ascending=False)


def track_comparison(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:return pd.DataFrame()
    rows=history.copy()
    rows['won']=(pd.to_numeric(rows['finish_position'],errors='coerce')==1).astype(int)
    grouped=rows.groupby('track',dropna=False).agg(
        starts=('horse','size'), races=('race_number',lambda x: len(x)),
        winners=('won','sum'), distinct_horses=('horse',lambda x: x.map(horse_key).nunique()),
        earliest=('race_date','min'), latest=('race_date','max'))
    grouped['win_rate_across_starters']=grouped['winners']/grouped['starts']
    return grouped.reset_index().sort_values('starts',ascending=False)
