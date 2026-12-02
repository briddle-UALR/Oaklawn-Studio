"""Read-only readiness of the model families with a Studio inference path."""
from importlib.util import find_spec

import form_research as archived
import prospective_form as upcoming


def row(name, scope, ready, detail, endpoint=None):
    return dict(name=name, scope=scope, ready=ready, detail=detail, endpoint=endpoint)

ERRORS = (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError)


def upcoming_models():
    catboost = find_spec('catboost') is not None
    try:
        directory, manifest = upcoming._freeze(upcoming.research.BASE)
        upcoming._check_code(manifest)
    except ERRORS:
        manifest = None
    rows = []
    for arm, name in upcoming.MODELS.items():
        filename = upcoming.FILENAMES[arm]
        try:
            if manifest is None or not catboost:
                raise archived.Refused('Frozen model evidence or CatBoost is unavailable.')
            archived._checked_bytes(directory / filename, manifest['files'][filename])
            ready = True
        except ERRORS:
            ready = False
        rows.append(row(name, 'Upcoming cards', ready,
                        'Eligible DRF PDF or Equibase XML' if ready else 'Model files or runtime unavailable',
                        'race_day_predictions'))

    return rows


def model_readiness():
    import form_model_review as review
    import v2_research

    rows = upcoming_models()
    catboost = find_spec('catboost') is not None
    study = archived.Research()
    for arm, name in archived.MODELS.items():
        try:
            files = study.manifest['files']
            if not study.database.is_file() or (arm.startswith('catboost') and not catboost):
                raise archived.Refused('Archived source or runtime unavailable.')
            for fold in study.manifest['folds']:
                stem = f'fold_{fold}_{arm}'
                for suffix in (('.json', '.cbm') if arm.startswith('catboost') else ('.json',)):
                    filename = stem + suffix
                    archived._checked_bytes(study.freeze / filename, files[filename])
            ready = True
        except ERRORS:
            ready = False
        rows.append(row(name, 'Archived form research', ready,
                        'Admitted Equibase SIMD XML' if ready else 'Archived source or model files unavailable',
                        'racing_form_predictions'))

    archive = [(meta[0], 'Saved research results', 'predictions') for key, meta in v2_research.MODELS.items()
               if key != 'morning_line']
    archive.extend((review.MODELS[key][0], 'Research artifacts', None) for key in ('catboost_24', 'catboost_19'))
    archive.extend([('V1 full-history logistic regression', 'Model record', 'ai_demo_future'),
                    ('Hong Kong logistic regression and TabNet', 'Earlier benchmarks', 'ai_demo')])
    return rows, archive
