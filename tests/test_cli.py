"""Smoke tests for the argparse CLI skeleton (milestone M0).

Nothing here needs torch, demucs or ffmpeg: the point of M0 is that the
command runs on a bare interpreter and fails loudly (exit code 3) on the
stages that are still placeholders.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from sunomidi_stemscribe import __version__
from sunomidi_stemscribe.cli import (
    EXIT_OK,
    EXIT_RUNTIME,
    EXIT_USAGE,
    build_parser,
    main,
)
from sunomidi_stemscribe.config import Settings

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("analyze", "stems", "drums", "midi", "run")
STAGE_MODULES = ("separation", "transcription", "drums", "rhythm", "velocity", "export",
                 "pipeline")


def fake_wav(
    tmp_path: Path, name: str = "demo.wav", payload: bytes = b"RIFF$\x00\x00\x00WAVEfmt "
) -> Path:
    """Write a tiny placeholder file with a real audio extension."""
    path = tmp_path / name
    path.write_bytes(payload)
    return path


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_top_level_help_lists_commands(capsys: pytest.CaptureFixture[str], flag: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([flag])
    assert exit_info.value.code == EXIT_OK
    out = capsys.readouterr().out
    for command in COMMANDS:
        assert command in out


def test_run_help_lists_common_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["run", "--help"])
    assert exit_info.value.code == EXIT_OK
    out = capsys.readouterr().out
    for option in ("--out", "--device", "--jobs", "--force"):
        assert option in out


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    assert exit_info.value.code == EXIT_OK
    assert "FILE" in capsys.readouterr().out


def test_subcommand_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == EXIT_USAGE
    assert "КОМАНДА" in capsys.readouterr().err


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == EXIT_OK
    assert __version__ in capsys.readouterr().out


def test_parser_shape() -> None:
    parser = build_parser()
    args = parser.parse_args(["run", "song.mp3", "--out", "res", "--device", "cpu", "--jobs", "4"])
    assert args.command == "run"
    assert args.out == Path("res")
    assert args.device == "cpu"
    assert args.jobs == 4
    assert args.song == Path("song.mp3")


def test_missing_input_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", str(tmp_path / "nope.wav")])
    assert code == EXIT_USAGE
    assert "не найден" in capsys.readouterr().err


def test_unsupported_extension(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "song.flac"
    path.write_bytes(b"fLaC")
    code = main(["analyze", str(path)])
    assert code == EXIT_USAGE
    err = capsys.readouterr().err
    assert ".flac" in err
    assert ".mp3" in err


def test_input_path_is_a_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "song.wav"
    folder.mkdir()
    code = main(["stems", str(folder)])
    assert code == EXIT_USAGE
    assert "не файл" in capsys.readouterr().err


def test_rejects_bad_jobs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    song = fake_wav(tmp_path)
    code = main(["stems", str(song), "--jobs", "0"])
    assert code == EXIT_USAGE
    assert ">= 1" in capsys.readouterr().err


def test_rejects_unknown_device(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    song = fake_wav(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(["stems", str(song), "--device", "tpu"])
    assert exit_info.value.code == EXIT_USAGE
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("command", ("analyze",))
def test_analyze_rejects_an_empty_file(command: str, tmp_path: Path,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    """M2 makes ``analyze`` real: an empty file fails in the stage, not as a stub."""
    song = tmp_path / "empty.wav"
    song.touch()
    code = main([command, str(song), "--out", str(tmp_path / "out")])
    assert code == EXIT_RUNTIME
    err = capsys.readouterr().err
    assert "пуст" in err
    assert "ещё не реализовано" not in err


def test_unreadable_input_fails_before_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty file is rejected by the stage, so no weights are downloaded."""
    song = tmp_path / "empty.wav"
    song.touch()
    code = main(["stems", str(song), "--out", str(tmp_path / "out")])
    assert code == EXIT_RUNTIME
    err = capsys.readouterr().err
    assert "пуст" in err
    assert "ещё не реализовано" not in err
    assert not (tmp_path / "out").exists()


def test_run_reports_blocked_stages(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A partial run (M1 only) still writes nothing and names the stubs."""
    song = tmp_path / "empty.wav"
    song.touch()
    code = main(["run", str(song), "--out", str(tmp_path / "out")])
    assert code == EXIT_RUNTIME
    assert "пуст" in capsys.readouterr().err


def test_verbose_prints_settings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    song = tmp_path / "empty.wav"
    song.touch()
    code = main(["stems", str(song), "-v", "--device", "cpu", "--jobs", "2"])
    assert code == EXIT_RUNTIME
    err = capsys.readouterr().err
    assert "устройство=cpu" in err
    assert "задач=2" in err


def test_modules_import_without_heavy_dependencies() -> None:
    for name in STAGE_MODULES:
        module = importlib.import_module(f"sunomidi_stemscribe.{name}")
        assert module.__doc__, f"{name} must carry a docstring"
    # The property is about *import time*, so it has to be measured in a fresh
    # interpreter: by the time this test runs, other test modules legitimately
    # have pretty_midi or librosa in this session's ``sys.modules``.
    script = (
        "import importlib, sys;"
        f"[importlib.import_module('sunomidi_stemscribe.{name}') for name in {STAGE_MODULES!r}];"
        "heavy = [m for m in ('torch', 'demucs', 'librosa', 'pretty_midi', 'basic_pitch')"
        " if m in sys.modules];"
        "print(','.join(heavy))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == EXIT_OK, result.stderr
    assert result.stdout.strip() == "", f"imported at import time: {result.stdout.strip()}"


def test_python_dash_m_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "sunomidi_stemscribe", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == EXIT_OK, result.stderr
    for command in COMMANDS:
        assert command in result.stdout


def test_split_duration_flag_is_parsed() -> None:
    """``--split-duration`` takes a mode name or a raw threshold; the config reads it."""
    parser = build_parser()

    auto = parser.parse_args(["run", "song.mp3", "--split-duration", "auto"])
    threshold = parser.parse_args(["midi", "song.mp3", "--split-duration", "250"])
    assert auto.split_duration == "auto"
    assert threshold.split_duration == "250"
    assert parser.parse_args(["run", "song.mp3"]).split_duration is None


def test_a_typo_in_split_duration_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    song = fake_wav(tmp_path)

    code = main(["run", str(song), "--split-duration", "loud"])

    assert code == EXIT_USAGE
    assert "split_duration" in capsys.readouterr().err


def test_split_basis_flag_is_parsed() -> None:
    """``--split-basis`` takes the two named modes; the config carries the choice."""
    parser = build_parser()

    weights = parser.parse_args(["run", "song.mp3", "--split-basis", "weights"])
    off = parser.parse_args(["midi", "song.mp3", "--split-basis", "off"])
    assert weights.split_basis == "weights"
    assert off.split_basis == "off"
    assert parser.parse_args(["run", "song.mp3"]).split_basis is None


def test_a_typo_in_split_basis_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    song = fake_wav(tmp_path)

    code = main(["run", str(song), "--split-basis", "weight"])

    assert code == EXIT_USAGE
    assert "split_basis" in capsys.readouterr().err


def test_the_two_split_bases_cannot_be_combined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    song = fake_wav(tmp_path)

    code = main(
        [
            "run", str(song),
            "--split-basis", "weights",
            "--split-duration", "auto",
        ]
    )

    assert code == EXIT_USAGE
    assert "mutually exclusive" in capsys.readouterr().err


def test_stem_policies_flag_is_parsed_and_defaults_to_on() -> None:
    """``--stem-policies`` is a switch of the per-stem table; ``on`` is the default."""
    parser = build_parser()

    assert parser.parse_args(["run", "song.mp3"]).stem_policies == "on"
    assert parser.parse_args(["midi", "song.mp3"]).stem_policies == "on"
    assert parser.parse_args(["run", "song.mp3", "--stem-policies", "off"]).stem_policies == "off"


def test_stem_policies_flag_is_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--help"])

    out = capsys.readouterr().out
    assert "--stem-policies" in out
    assert "on" in out and "off" in out


def test_python_dash_m_run_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "sunomidi_stemscribe", "run", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == EXIT_OK, result.stderr
    for option in ("--out", "--device", "--jobs"):
        assert option in result.stdout


def test_preset_flag_is_parsed_and_defaults_to_full() -> None:
    """``--preset`` names a combination; unset means ``full`` (today's behaviour)."""
    parser = build_parser()

    assert parser.parse_args(["run", "song.mp3"]).preset is None
    assert parser.parse_args(["midi", "song.mp3"]).preset is None
    simple = parser.parse_args(["run", "song.mp3", "--preset", "simple"])
    full = parser.parse_args(["midi", "song.mp3", "--preset", "full"])
    assert simple.preset == "simple"
    assert full.preset == "full"

    assert Settings.from_cli(preset=None).preset == "full"
    assert Settings.from_cli(preset=simple.preset).preset == "simple"
    assert Settings.from_cli(preset=full.preset).preset == "full"


def test_preset_flag_is_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--help"])

    out = capsys.readouterr().out
    assert "--preset" in out
    assert "full" in out and "simple" in out and "two" in out
    assert "four-track" in out or "четыре дорожки" in out
    assert "six-track" in out or "шесть дорожек" in out


def test_two_preset_is_parsed_and_reaches_the_settings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--preset two`` is a third choice, and ``full`` stays the default."""
    parser = build_parser()

    two = parser.parse_args(["run", "song.mp3", "--preset", "two"])
    assert two.preset == "two"

    settings = Settings.from_cli(preset=two.preset)
    assert settings.preset == "two"
    assert settings.stem_policies.for_stem("other").split_basis == "median"

    # A fourth name is not a preset; ``argparse`` refuses it as a usage error.
    with pytest.raises(SystemExit) as exit_info:
        main(["run", "song.mp3", "--preset", "three"])
    assert exit_info.value.code == EXIT_USAGE
    assert "invalid choice" in capsys.readouterr().err


def test_two_preset_with_a_dividing_base_is_a_usage_error_with_a_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The contradiction is refused before a single model is loaded."""
    song = fake_wav(tmp_path)

    code = main(["run", str(song), "--preset", "two", "--split-basis", "weights"])

    assert code == EXIT_USAGE
    err = capsys.readouterr().err
    assert "two" in err
    assert "Подсказка" in err
    assert "--preset full" in err


def test_simple_preset_with_the_weighted_base_is_a_usage_error_with_a_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The contradiction is refused before a single model is loaded."""
    song = fake_wav(tmp_path)

    code = main(
        ["run", str(song), "--preset", "simple", "--split-basis", "weights"]
    )

    assert code == EXIT_USAGE
    err = capsys.readouterr().err
    assert "simple" in err
    assert "Подсказка" in err
    assert "--preset full" in err


def test_a_typo_in_preset_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    song = fake_wav(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        main(["run", str(song), "--preset", "simlpe"])

    assert exit_info.value.code == EXIT_USAGE
    assert "invalid choice" in capsys.readouterr().err
