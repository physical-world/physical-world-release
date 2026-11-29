"""Recompute Reacher and FetchSlide success curves from bound endpoint errors.

The reference threshold of each curve is the environment's planning success
threshold (``planning.task`` of ``configs/evaluation/<environment>.yaml``).
"""
import json
from pathlib import Path

import numpy as np

from physicalworld.runtime.configuration import compose


# Converts a threshold grid to the unit of the planning errors (radians, metres).
GRID_UNITS = {'degree': np.deg2rad, 'centimeter': lambda grid: np.asarray(grid)/100}
# The planning success threshold in the unit of a grid.
REFERENCES = {'degree': lambda task: task.success_threshold_deg, 'centimeter': lambda task: task.success_threshold_m * 100}


def reference_threshold(environment, grid_unit):
    """The environment's planning success threshold, in ``grid_unit``."""
    return REFERENCES[grid_unit](compose(f'entry/test/{environment}/vanilla').planning.task)


def endpoint_errors(result, error_key):
    """Return each target's error after the first planning round (25 controls in Reacher)."""
    return np.asarray([row['outcomes'][0][error_key] for row in result['per_target']])


def success_curve(errors, thresholds, *, strict):
    values = errors[:, None]
    tolerance = np.asarray(thresholds)[None]
    successes = values < tolerance if strict else values <= tolerance
    return successes.mean(axis=0)*100


def threshold_curves(config, environment, results):
    settings = config['environments'][environment]
    # Reacher counts an error equal to the threshold as a failure, FetchSlide as a success.
    thresholds = GRID_UNITS[settings['grid_unit']](settings['grid'])
    reference = reference_threshold(environment, settings['grid_unit'])
    records = {}
    for method,asset in settings['results'].items():
        path = Path(results)/environment/asset['method']/'0_result_planning.json'
        result = json.loads(path.read_text())
        errors = endpoint_errors(result, settings['error_key'])
        rates = success_curve(errors, thresholds, strict=settings['strict'])
        records[method] = {'errors':errors.tolist(), 'curve_percent':rates.tolist(), 'count':len(errors),
                           'source_episodes':[row['source_episode'] for row in result['per_target']],
                           'source':str(path), 'grid':settings['grid'], 'reference_rate':float(rates[settings['grid'].index(reference)])}
    return records


def main():
    import argparse
    from tools.analysis.artifacts import create_output
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analysis/success_thresholds.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True,
                        help='Planning results laid out as <environment>/<method>/0_result_planning.json')
    parser.add_argument('--environments', nargs='+', choices=['reacher','fetch_slide'], default=['reacher','fetch_slide'])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = create_output(args.output, config)
    curves = {environment:threshold_curves(config, environment, args.results) for environment in args.environments}
    (output/'curves.json').write_text(json.dumps(curves, indent=2)+'\n')


if __name__ == '__main__':
    main()
