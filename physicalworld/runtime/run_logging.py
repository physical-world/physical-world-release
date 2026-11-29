"""Write identical metric names, steps and image pixels to W&B and TensorBoard."""

from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import wandb


def tensorboard_rows(directory, last_step):
    """Read the scalars and images of a TensorBoard directory up to ``last_step``, grouped by step.

    Args:
        directory: TensorBoard directory of a run.
        last_step: Last step to read.

    Returns:
        ``{step: {tag: value}}`` in increasing step order, with the last value
        written for each tag and step: scalars as floats, images as HWC
        ``uint8`` arrays.
    """
    from PIL import Image
    from tensorboard.backend.event_processing import event_accumulator
    from tensorboard.util.tensor_util import make_ndarray

    events = event_accumulator.EventAccumulator(
        str(directory), size_guidance={event_accumulator.TENSORS: 0, event_accumulator.IMAGES: 0,
                                       event_accumulator.SCALARS: 0}, purge_orphaned_data=False)
    events.Reload()
    rows = defaultdict(dict)
    tags = events.Tags()
    for tag in tags[event_accumulator.TENSORS]:
        for event in events.Tensors(tag):
            if event.step <= last_step:
                rows[event.step][tag] = float(make_ndarray(event.tensor_proto))
    for tag in tags[event_accumulator.IMAGES]:
        for event in events.Images(tag):
            if event.step <= last_step:
                rows[event.step][tag] = np.asarray(Image.open(io.BytesIO(event.encoded_image_string)))
    return dict(sorted(rows.items()))


class RunLogger:
    """Log a training run to a new W&B run and to TensorBoard in the run directory.

    The W&B run id is recorded in ``wandb.json``. A resumed run starts by
    writing the curves of the run it continues, up to the resumed step, to
    its own TensorBoard and W&B run: the scalars and images of that run's
    TensorBoard (the last value of each step; the points of an interrupted
    epoch after the resumed state are left out). Since a resumed run's own
    TensorBoard then holds the whole curve, every run directory has the curve
    from the first step, also along a chain of resumes.

    Args:
        directory: Run directory.
        project: W&B project.
        config: Run configuration recorded by W&B.
        mode: W&B mode (``online``, ``offline`` or ``disabled``).
        resumed: ``(run directory, step)`` of the state a resumed run
            continues, or ``None``.
    """

    def __init__(self, directory, *, project, config, mode, resumed):
        directory = Path(directory)
        run_id = wandb.util.generate_id()
        self.run = wandb.init(project=project, id=run_id, name=directory.name,
                              config=config, dir=str(directory), mode=mode)
        self.writer = SummaryWriter(str(directory / "tensorboard"))
        metadata = {"id": run_id, "name": directory.name, "project": project,
                    "mode": mode, "url": self.run.get_url() if mode == "online" else None}
        (directory / "wandb.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if resumed is not None:
            source, step = resumed
            for row_step, values in tensorboard_rows(Path(source) / "tensorboard", step).items():
                self._write(values, row_step)
            self.flush()

    def _write(self, values, global_step):
        """Write floats and HWC ``uint8`` images of one step to TensorBoard and to the step's W&B row.

        The floats are logged before the images, in a call of their own, as
        during training: W&B names an image file after the row's step at the
        time it receives the image.
        """
        scalars, images = {}, {}
        for key, value in values.items():
            if isinstance(value, np.ndarray):
                self.writer.add_image(key, value, global_step, dataformats="HWC")
                images[key] = wandb.Image(value)
            else:
                self.writer.add_scalar(key, value, global_step, new_style=True, double_precision=True)
                scalars[key] = value
        for row in (scalars, images):
            if row:
                self.run.log(row, step=global_step, commit=False)

    def log(self, metrics, global_step, images=None):
        """Accumulate same-step calls; the next step or close commits W&B's row.

        Write each key at most once per step: W&B keeps only the last value
        in a row, while TensorBoard keeps every point.
        """
        values = {key: float(value) for key, value in metrics.items()}
        for key, image in (images or {}).items():
            values[key] = ((image.detach().cpu() + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
        self._write(values, global_step)

    def flush(self):
        """Write the TensorBoard events to disk; trainers call it at the end of every epoch."""
        self.writer.flush()

    def close(self):
        try:
            self.writer.close()
        finally:
            self.run.finish()


def epoch_metrics(epoch, **phases):
    """Name per-epoch means `{phase}/epoch/{key}`, as DINO-WM's fit logs them."""
    return {"epoch": epoch, **{f"{phase}/epoch/{key}": value
                               for phase, metrics in phases.items() for key, value in metrics.items()}}
