"""Deterministic race summaries from saved probabilities and per-runner SHAP values."""

FEATURES = {
    'distance_furlongs': 'Race distance', 'log_purse': 'Log-scaled purse', 'horse_age': 'Horse age',
    'is_female': 'Sex indicator', 'actual_weight': 'Assigned weight', 'printed_field_size': 'Printed field size',
    'days_since_last_printed_line': 'Days since latest printed run',
    'last_printed_finish_score': 'Latest finish score',
    'mean_printed_finish_score_last3': 'Recent average finish score',
    'printed_top3_rate_last5': 'Recent top-three rate', 'near_distance_lines_last5': 'Recent runs at similar distances',
    'near_distance_mean_printed_finish_last5': 'Similar-distance average finish score',
    'printed_form_rank_pct': 'Field-relative recent form',
    'weight_vs_printed_field_mean': 'Weight versus the field average',
    'morning_line_implied': 'Morning-line implied probability', 'morning_line_share': 'Morning-line field share',
    'morning_line_rank_pct': 'Morning-line rank within the field',
}

FORM = (
    ('last_printed_finish_score', '{:.0%}'), ('mean_printed_finish_score_last3', '{:.0%}'),
    ('printed_top3_rate_last5', '{:.0%}'), ('days_since_last_printed_line', '{:.0f} days'),
    ('printed_form_rank_pct', '{:.0%}'), ('near_distance_lines_last5', '{:.0f} runs'),
    ('near_distance_mean_printed_finish_last5', '{:.0%}'),
)


def explain(race):
    first, second, *rest = race['rows']
    gap = first['probability'] - second['probability']
    race_lead = (f"#{first['program']} ranks first at {first['probability']:.1%}. "
                 f"The gap to #{second['program']} is {gap * 100:.1f} percentage points, "
                 f"with {1 - first['probability']:.1%} of the probability on the rest of the field.")
    first_effects = first.get('effects', [])
    second_effects = {item['feature']: item['logit_effect'] for item in second.get('effects', [])}
    differences = [(item['logit_effect'] - second_effects[key], FEATURES[key])
                   for item in first_effects if (key := item['feature']) in FEATURES and key in second_effects]
    advantage, reason = max(differences, default=(0, ''))
    comparison = (f"{reason} contributed {advantage:.3f} more raw-score points to "
                  f"#{first['program']} than to #{second['program']}, the largest favorable difference.") if advantage > 0 and gap > 0 else ''
    positive, negative, context = [], [], []
    for item in sorted(first_effects, key=lambda factor: -abs(factor['logit_effect'])):
        key, effect = item['feature'], item['logit_effect']
        if key not in FEATURES or effect == 0:
            continue
        (positive if effect > 0 else negative).append(f'{FEATURES[key]} ({effect:+.3f})')
    inputs = {item['feature']: item.get('input_value') for item in first_effects}
    for key, fmt in FORM:
        if key in inputs and inputs[key] is not None:
            context.append(f'{FEATURES[key]} {fmt.format(inputs[key])}')
    latest = inputs.get('last_printed_finish_score')
    average = inputs.get('mean_printed_finish_score_last3')
    recent = ''
    if latest is not None and average is not None and latest != average:
        recent = ('The latest normalized finish was above the recent average.' if latest > average
                  else 'The latest normalized finish was below the recent average.')
    market = sorted((row for row in race['rows'] if row.get('baseline_probability') is not None),
                    key=lambda row: (-row['baseline_probability'], row['program']))
    baseline = relation = ''
    if len(market) == len(race['rows']):
        baseline = (f"The morning-line top program is #{market[0]['program']} ({market[0]['baseline_probability']:.1%}). "
                    f"The model’s first choice has a {first['baseline_probability']:.1%} morning-line baseline.")
        relation = ('The model and the morning-line baseline share a top program.'
                    if first['baseline_probability'] == market[0]['baseline_probability']
                    else 'The model and the morning-line baseline favor different programs.')
    competitors = ', '.join(f"#{row['program']} ({row['probability']:.1%})" for row in [second, *rest[:1]])
    return {'lead': race_lead, 'comparison': comparison, 'reason': reason if comparison else 'Model score',
            'positive': positive[:3], 'negative': negative[:3], 'form': context, 'recent': recent,
            'competitors': competitors, 'baseline': baseline, 'baseline_relation': relation, 'gap': gap}


def status(race):
    if not race['blocked']:
        return 'AI prediction'
    if any(row.get('baseline_probability') is not None for row in race['rows']):
        return 'Baseline only'
    return 'Blocked'


def export_explanation(race):
    analysis = race.get('analysis')
    if not analysis:
        return ''
    parts = [analysis['lead'], analysis['comparison'], f"Closest competitors are {analysis['competitors']}.",
             analysis.get('baseline_relation', '')]
    if analysis['positive']:
        parts.append(f"Score increases from {', '.join(analysis['positive'])}.")
    if analysis['negative']:
        parts.append(f"Score decreases from {', '.join(analysis['negative'])}.")
    return ' '.join(part for part in parts if part)
