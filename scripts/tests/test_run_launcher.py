"""scripts/run.py plans and the scripts/ mode launchers, without starting any process."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import _launcher  # noqa: E402
import record  # noqa: E402
import visualize  # noqa: E402
from config.run import build_parser, build_plan  # noqa: E402


@pytest.mark.parametrize('launcher', [record, visualize])
def test_every_mode_runs_an_existing_src_entry_point(launcher):
    for mode, (path, _) in launcher.MODES.items():
        assert (ROOT / path).is_file(), mode
        command = _launcher.command(launcher.MODES, mode, ['--x', '1'])
        assert command[-3:] == [str(ROOT / path), '--x', '1']  # arguments pass through unchanged


def test_unknown_or_missing_mode_prints_usage_and_fails(capsys):
    with pytest.raises(SystemExit) as missing:
        _launcher.main('summary', record.MODES, [])
    assert missing.value.code == 2 and 'single' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown mode 'bogus'"):
        _launcher.main('summary', record.MODES, ['bogus'])


def plan(*argv):
    args, extra = build_parser().parse_known_args(argv)
    command = build_plan(args, extra)['command']
    assert command[0] == sys.executable
    return [Path(part).name if part.startswith(str(ROOT)) else part for part in command[1:]]


def test_collect_uses_the_recording_launcher():
    assert plan('collect', 'arx_left_wrist_only')[:2] == ['record.py', 'single']


def test_piperx_collection_dry_run_prints_a_serializable_command(capsys):
    import json
    from config.run import main
    main(['collect', 'piperx_single', '--dry-run'])
    resolved = json.loads(capsys.readouterr().out)
    assert Path(resolved['command'][1]).name == 'record_piperx.py'
    assert resolved['task'] == 'piperx_single'
    assert all(isinstance(part, str) for part in resolved['command'])


def test_view_and_replay_resolve_robot_from_the_task():
    view = plan('view', 'arx_left_wrist_only', '24')
    assert view[:4] == ['visualize.py', 'episode', '--robot', 'arx']
    assert view[-3:] == ['--episode_idx', '24', '--rerun']
    assert plan('replay', 'arx_left_wrist_only', '24', '27')[-3:] == ['--review_replay', '24', '27']
    assert plan('replay', 'arx_right', '3')[-2:] == ['--review_replay', '3']


@pytest.mark.parametrize('workflow', ['train', 'infer', 'serve'])
def test_removed_workflows_are_rejected(workflow):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([workflow, 'piperx_single'])
    assert error.value.code == 2
