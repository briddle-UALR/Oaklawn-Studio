"""Explicit horse alias review; never fuzzy-merge distinct animals automatically.

Aliases change the DISPLAY name only. Horse identity comes from verified registration IDs
(history_features.identity_key), never from names, so an alias cannot join or split histories.
save_aliases() additionally refuses aliases that are ambiguous or would name two registered horses.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from history_features import horse_key

ALIASES_PATH=Path(__file__).resolve().parent.parent/'data'/'horse_aliases.csv'

def load_aliases():
    if not ALIASES_PATH.exists():
        return pd.DataFrame(columns=['variant','canonical'])
    df=pd.read_csv(ALIASES_PATH).fillna('')
    if not {'variant','canonical'}.issubset(df.columns):
        raise ValueError('horse_aliases.csv must have variant and canonical columns.')
    return df[['variant','canonical']]

def canonical_key(horse,aliases=None):
    key=horse_key(horse)
    if aliases is None:
        aliases=load_aliases()
    lookup={horse_key(x.variant):horse_key(x.canonical) for x in aliases.itertuples(index=False)}
    return lookup.get(key,key)

def apply_aliases(data:pd.DataFrame, aliases=None):
    """Rename the display column `horse`; the printed name is kept in `horse_as_printed` and no
    identity column is touched."""
    df=data.copy()
    aliases=load_aliases() if aliases is None else aliases
    if df.empty or 'horse' not in df or aliases.empty:return df
    replacements={horse_key(x.variant):str(x.canonical) for x in aliases.itertuples(index=False)}
    if 'horse_as_printed' not in df:
        df['horse_as_printed']=df['horse']
    df['horse']=df['horse'].map(lambda x:replacements.get(horse_key(x),x))
    return df

def save_aliases(df, registry=None):
    """Save reviewed display-name aliases.

    `registry` maps a normalised name to the set of registration IDs printed under it (for example
    built read-only from Equibase). It is required: without it an alias cannot be checked, so saving
    fails closed. Refused: a variant listed twice, a no-op alias, a chain (a canonical that is also a
    variant), a name printed for more than one registered horse, and an alias whose two names belong
    to different registration IDs (it would present two horses as one)."""
    if registry is None:
        raise ValueError('A name -> registration ID registry is required to check aliases; nothing saved.')
    reg={horse_key(k):set(v) for k,v in dict(registry).items()}
    df=df[['variant','canonical']].fillna('').astype(str)
    df=df[(df.variant.str.strip()!='') & (df.canonical.str.strip()!='')]
    variants,canonicals=df.variant.map(horse_key),df.canonical.map(horse_key)
    if variants.duplicated().any():
        raise ValueError('Each alternative name should appear only once.')
    if (variants==canonicals).any():
        raise ValueError('Aliases must represent a genuinely different name.')
    if set(canonicals) & set(variants):
        raise ValueError('Alias chains are ambiguous: a canonical name is also listed as a variant.')
    for v,c in zip(variants,canonicals):
        ids_v,ids_c=reg.get(v,set()),reg.get(c,set())
        if len(ids_v)>1 or len(ids_c)>1:
            raise ValueError(f'"{v}" or "{c}" is printed for more than one registered horse; an alias would be ambiguous.')
        if ids_v and ids_c and ids_v!=ids_c:
            raise ValueError(f'"{v}" and "{c}" belong to different registration IDs; an alias would present two horses as one.')
    ALIASES_PATH.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(ALIASES_PATH,index=False)
    return len(df)
