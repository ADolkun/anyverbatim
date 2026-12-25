import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def gate_gaps(workflow: str) -> set[str]:
    """Name the jobs the gate does not wait for, and the names it waits for that are no job."""
    jobs = yaml.safe_load(workflow)["jobs"]
    assert jobs["gate"]["name"] == "CI gate"
    return set(jobs["gate"]["needs"]) ^ (jobs.keys() - {"gate"})


def test_the_one_required_check_waits_for_every_job() -> None:
    assert gate_gaps(WORKFLOW.read_text(encoding="utf-8")) == set()


@pytest.mark.parametrize("header", ["lint:", "lint: # quick", '"lint":', "lint: "])
def test_a_job_outside_needs_is_named_however_it_is_written(header: str) -> None:
    workflow = f"jobs:\n  check: {{}}\n  {header}\n    runs-on: x\n  gate:\n    name: CI gate\n    needs: [check]\n"
    assert gate_gaps(workflow) == {"lint"}


def run_gate(tmp_path: Path, results: str, macos: str, event: str) -> tuple[int, str]:
    """Run the gate's script with a `gh` that only records its arguments; return the exit code and what `gh` got."""
    script = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["gate"]["steps"][0]["run"]
    calls = tmp_path / "calls"
    for name, body in (("gh", f'echo "$@" >> "{calls}"'), ("sleep", ":")):
        (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (tmp_path / name).chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RESULTS": results,
        "MACOS": macos,
        "EVENT": event,
        "GITHUB_RUN_ID": "7",
        "GITHUB_REPOSITORY": "owner/repo",
    }
    done = subprocess.run(["bash", "-e", "-c", script], env=env, check=False, capture_output=True)
    return done.returncode, calls.read_text(encoding="utf-8") if calls.exists() else ""


@pytest.mark.parametrize(
    ("results", "macos", "event", "code", "cancels"),
    [
        ("success success success success", "success", "pull_request", 0, False),
        ("success success skipped skipped", "success", "push", 0, False),
        ("success abandoned skipped success", "abandoned", "pull_request", 1, False),
        ("success abandoned skipped skipped", "abandoned", "push", 1, True),
        # A real fault beside the missing Mac stays a failure.
        ("failure abandoned skipped skipped", "abandoned", "push", 1, False),
        ("success failure skipped skipped", "failure", "push", 1, False),
        # What a job that hit its time limit gets.
        ("success cancelled skipped skipped", "cancelled", "push", 1, False),
    ],
)
def test_the_gate_passes_no_missing_mac_and_cancels_main_only_for_that(
    tmp_path: Path, results: str, macos: str, event: str, code: int, *, cancels: bool
) -> None:
    exit_code, calls = run_gate(tmp_path, results, macos, event)

    assert exit_code == code
    assert calls == ("run cancel 7 --repo owner/repo\n" if cancels else "")
