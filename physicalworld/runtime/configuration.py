"""Compose experiment configurations outside the Hydra entry points."""

from __future__ import annotations

from collections.abc import Sequence

from omegaconf import DictConfig


def compose(name: str, overrides: Sequence[str] = ()) -> DictConfig:
    """Compose the configuration ``configs/<name>.yaml``.

    For ``entry/train/<environment>/<experiment>`` and ``entry/test/<environment>/<method>``
    the result equals the configuration that ``train.py`` and ``test.py``
    receive for ``<environment>/<experiment>`` and the same overrides.

    Args:
        name: Configuration name below ``configs/``, for example
            ``entry/test/pusht/physical_world``.
        overrides: Hydra overrides, as given on the command line.

    Returns:
        The composed configuration, unresolved.
    """
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from physicalworld.runtime.checkpoints import ROOT

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'configs')):
        return hydra_compose(config_name=name, overrides=list(overrides))
