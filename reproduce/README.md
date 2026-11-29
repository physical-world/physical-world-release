# Reproducing Paper Results

This folder holds the evaluation targets and context clips behind the paper's prediction and planning results. By default, evaluation samples 75 targets and their context clips from `target_seed` and `context_seed`; pass the files below to evaluate on the paper's selection instead.

Download the checkpoints and datasets first (see the [main README](../README.md)).

| Environment | Workflow | Targets | Contexts |
| --- | --- | --- | --- |
| Push-T | `nonplanning`, `planning` | `pusht/targets.json` | `pusht/contexts.json` |
| Reacher | `nonplanning`, `planning` | `reacher/targets.json` | `reacher/contexts.json` |
| BeerPong | `nonplanning` | `beerpong/targets_nonplanning.json` | `beerpong/contexts_nonplanning.json` |
| BeerPong | `planning` | `beerpong/targets_planning.json` | `beerpong/contexts_planning.json` |
| FetchSlide | `nonplanning` | `fetch_slide/targets_nonplanning.json` | `fetch_slide/contexts_nonplanning.json` |
| FetchSlide | `planning` | `fetch_slide/targets_planning.json` | `fetch_slide/contexts_planning.json` |

All methods share the same targets. The contexts are read only by methods conditioned on a context clip (`physical_world`, `prefix_context`, `estimated_physics`, `lewm_physical_world`, `tc_lewm_physical_world`); other methods ignore them.

## Commands

```bash
pixi run python test.py reacher/physical_world workflow=planning \
    target_manifest=reproduce/reacher/targets.json context_manifest=reproduce/reacher/contexts.json
pixi run python test.py beerpong/vanilla workflow=nonplanning \
    target_manifest=reproduce/beerpong/targets_nonplanning.json
pixi run python test.py fetch_slide/long_history workflow=planning \
    target_manifest=reproduce/fetch_slide/targets_planning.json
pixi run python test.py pusht/lewm_physical_world workflow=nonplanning \
    target_manifest=reproduce/pusht/targets.json context_manifest=reproduce/pusht/contexts.json
```

For the analysis figures, see the Analysis section of the [main README](../README.md#analysis).
