"""Collect, view and replay recordings by task name.

    python scripts/run.py collect piperx_single
    python scripts/run.py view piperx_single 24
    python scripts/run.py replay piperx_single 24 27

Use pi_rollout/pi05_rollout.py for Pi0.5 policy execution.
--dry-run prints the resolved command without starting a process.
"""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
from pathlib import Path
import sys

from config.task_config import load_task_config, select_task_config

SOURCE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = SOURCE_ROOT.parent / 'scripts'


def resolve_task(value):
    path = Path(value).expanduser()
    if path.is_file() or '/' in value or path.suffix in ('.yaml', '.yml'):
        task = load_task_config(path)
    else:
        task = select_task_config(value)
    if task is None:
        raise ValueError(f'Unknown task {value!r}')
    return task


def script(name, *args):
    """A scripts/ launcher invocation; the launchers own the src/ entry-point paths."""
    return [str(SCRIPTS_ROOT / name), *map(str, args)]


def build_plan(args, extra=()):
    """Resolve names without importing runtime code or starting any processes.

    EXTRA options are appended unchanged for the selected entry point.
    """
    plan = dict(workflow=args.workflow)
    if args.workflow not in ('collect', 'view', 'replay'):
        raise ValueError('Use pi_rollout/pi05_rollout.py for policy execution')
    task = resolve_task(args.name)
    robot_type = task.as_dict()['robot']['type']
    if robot_type == 'rebot':
        raise ValueError('This launcher supports PiperX and ARX recordings')
    if args.workflow == 'collect':
        if robot_type == 'piperx':
            runner = [str(SOURCE_ROOT / 'recording' / 'record_piperx.py'),
                      '--task-config', str(task.source)]
        else:
            runner = script('record.py', 'single',
                            '--task_name', task.name, '--task-config', task.source)
    else:
        robot = task.legacy()['robot_type']
        runner = script('visualize.py', 'episode', '--robot', robot,
                        '--task_name', task.name, '--task-config', task.source)
        if args.workflow == 'view':
            runner += ['--episode_idx', str(args.episode), '--rerun']
        else:
            runner += ['--review_replay', *map(str, args.episodes)]
    plan['task'] = task.name
    plan['task_config'] = str(task.source)
    plan['command'] = [sys.executable, *runner, *extra]
    return plan


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Options not listed for a workflow are passed unchanged to its entry point.')
    commands = parser.add_subparsers(dest='workflow', required=True)

    def add(name, help, target):
        command = commands.add_parser(name, help=help, allow_abbrev=False)
        command.add_argument('name', help=target)
        command.add_argument('--dry-run', action='store_true',
                             help='Print the resolved command as JSON without starting a process')
        return command

    add('collect', 'Collect demonstrations with the existing recorder', 'Task name or YAML path')
    view = add('view', 'View a recorded episode in Rerun', 'Task name or YAML path')
    view.add_argument('episode', type=int, help='Episode index')
    replay = add('replay', 'Replay recorded episodes on the robot', 'Task name or YAML path')
    replay.add_argument('episodes', type=int, nargs='+',
                        help='Episode indices, reviewed in order with the start-pose overlay and gain prompt')
    return parser


def main(argv=None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    try:
        plan = build_plan(args, extra)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # Preserve interpreter flags, environment, cwd, exit status and signals.
    interpreter_args = sys.orig_argv[1:len(sys.orig_argv) - len(sys.argv)]
    command = [sys.executable, *interpreter_args, *plan['command'][1:]]
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
