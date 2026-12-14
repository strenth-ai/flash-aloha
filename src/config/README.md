# Configuration

Task YAML (`tasks/`) defines cameras, physical arm/CAN assignments, capture/action
rate, prediction horizon, and dataset location. The PiperX task is
[`piperx_single.yaml`](tasks/piperx_single.yaml).

`scripts/run.py` resolves a task name or YAML path for the retained workflows:

| Command | Runs |
| --- | --- |
| `run.py collect piperx_single` | `src/recording/record_piperx.py` |
| `run.py view TASK EPISODE` | `scripts/visualize.py episode --rerun` |
| `run.py replay TASK EPISODE [EPISODE ...]` | `scripts/visualize.py episode --review_replay` |

`--dry-run` prints the command as JSON without starting hardware. Additional
options pass through to the selected entry point. ARX collection compatibility
continues through `scripts/record.py single`.

Run Pi0.5 with [`pi_rollout/pi05_rollout.py`](../../pi_rollout/README.md).
The `train`, `infer`, and `serve` launcher commands have been removed.

Training recipes and inference profiles remain as shared configuration contracts
and support for episode previews. Their offline checkers and config-creation tools
remain available under `scripts/config/`. Task invariants, checkpoint rates,
masking, and RTC declarations still apply.
