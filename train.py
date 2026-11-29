"""Train a world model or a physics estimator from a Hydra configuration.

Usage::

    python train.py <config name> [overrides ...]
    accelerate launch train.py <config name> [overrides ...]

``<config name>`` is a training configuration ``configs/entry/train/<config
name>.yaml``, for example ``reacher/physical_world`` or ``pusht/estimator``. Its
``trainer`` field selects the training routine; a run is written to
``logs/train/<config name>/<timestamp>/``, and ``training.resume_from`` continues
a run in its own directory.
"""
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig

from physicalworld.training.dinowm import train_dinowm
from physicalworld.training.estimator_training import train_estimator
from physicalworld.training.lewm_decoder_training import train_lewm_decoder
from physicalworld.training.lewm_training import train_lewm

TRAINERS = {
    'dinowm': train_dinowm,
    'lewm': train_lewm,
    'lewm_decoder': train_lewm_decoder,
    'estimator': train_estimator,
}


@hydra.main(version_base='1.3', config_path='configs', config_name=None)
def main(config):
    """Run the training routine named by ``config.trainer``.

    Args:
        config: Composed training configuration.

    Raises:
        ValueError: No training config name was given.
    """
    if 'trainer' not in config:
        raise ValueError('Give a training config name: python train.py <config name> [overrides ...]')
    TRAINERS[config.trainer](config, HydraConfig.get().job.config_name.removeprefix('entry/train/'))


if __name__ == '__main__':
    # Hydra expects --config-name; also accept the name as the first positional argument.
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-') and '=' not in sys.argv[1]:
        name = sys.argv[1]
        configs = Path(__file__).resolve().parent / 'configs'
        entry = configs / 'entry'
        if not (entry / 'train' / f'{name}.yaml').is_file() and (entry / 'test' / f'{name}.yaml').is_file():
            raise SystemExit(f'{name} is an evaluation-only configuration; evaluate it with test.py')
        sys.argv[1:2] = ['--config-name', f'entry/train/{name}']
    main()
