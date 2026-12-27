import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = {
    path.name: yaml.safe_load(path.read_text(encoding="utf-8"))
    for path in (Path(__file__).parents[1] / ".github" / "workflows").glob("*.yml")
}
RERUN = WORKFLOWS["rerun-missing-mac.yml"]
STEP = RERUN["jobs"]["rerun"]["steps"][0]

NO_MAC = "The job was not acquired by Runner of type hosted even after multiple attempts"
SUPERSEDED = "Canceling since a higher priority waiting request for ci-CI-83 exists"
STOPPED = "The run was canceled by @owner."
TIMED_OUT = "The job has exceeded the maximum execution time of 20m0s"
SHA = "a" * 40
NEWER = "b" * 40

type Json = dict[str, object]


def job(label: str, conclusion: str, *failed_steps: str) -> Json:
    steps = [{"name": "Set up job", "conclusion": "success"}]
    steps += [{"name": name, "conclusion": "failure"} for name in failed_steps]
    return {"id": 7 if "macos" in label else 8, "labels": [label], "conclusion": conclusion, "steps": steps}


def pull(state: str = "open", author: str = "dependabot[bot]", head: str = SHA) -> Json:
    return {"state": state, "user": {"login": author}, "head": {"sha": head}}


MAC = job("macos-latest", "cancelled")
CHECK = job("ubuntu-24.04-arm", "success")
REVIEW = job("ubuntu-latest", "skipped")
GATE = job("ubuntu-latest", "failure", WORKFLOWS["ci.yml"]["jobs"]["gate"]["steps"][0]["name"])


def run_script(
    tmp_path: Path,
    jobs: list[Json],
    *,
    note: str = NO_MAC,
    head: str = SHA,
    pulls: list[Json] | None = None,
    attempt: int = 1,
    refused_as: str | None = None,
    unanswered: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run the workflow's script on canned answers; also say whether it asked for the re-run."""
    answers = {
        f"actions/runs/5/attempts/{attempt}/jobs": {"jobs": jobs},
        "check-runs/7/annotations": [{"message": "Due to capacity constraints"}, {"message": note}],
        "commits/heads/main": {"sha": head},
        f"commits/{SHA}/pulls": pulls or [],
    }
    if refused_as:
        answers["actions/runs/5"] = {"status": refused_as}
    if unanswered:
        del answers[unanswered]
    for path, answer in answers.items():
        file = tmp_path / "repos/owner/repo" / path / "answer.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(answer), encoding="utf-8")
    calls = tmp_path / "calls"
    gh = tmp_path / "gh"
    # The real filters, on those answers: `gh api [--paginate] PATH --jq FILTER`.
    gh.write_text(
        f"""#!/bin/sh
if [ "$1" = run ]; then echo "$*" >> "{calls}"; exit {0 if refused_as is None else 1}; fi
[ "$2" != --paginate ] || shift
jq -r "$4" "{tmp_path}/$2/answer.json" || exit 1
""",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GH_REPO": "owner/repo",
        "RUN": "5",
        "ATTEMPT": str(attempt),
        "EVENT": "push" if pulls is None else "pull_request",
        "SHA": SHA,
        "MAX_ATTEMPTS": str(STEP["env"]["MAX_ATTEMPTS"]),
    }

    done = subprocess.run(["bash", "-e", "-c", STEP["run"]], env=env, check=False, capture_output=True, text=True)

    called = calls.read_text(encoding="utf-8") if calls.exists() else ""
    assert called in {"", "run rerun 5 --failed\n"}
    return done, bool(called)


@pytest.mark.parametrize(
    ("jobs", "note", "reruns"),
    [
        ([CHECK, MAC, REVIEW, GATE], NO_MAC, True),
        # A real fault beside the missing Mac.
        ([job("ubuntu-24.04-arm", "failure", "Run make check"), MAC, REVIEW, GATE], NO_MAC, False),
        ([job("ubuntu-24.04-arm", "cancelled"), MAC, REVIEW, GATE], NO_MAC, False),
        ([CHECK, job("macos-latest", "failure", "Run make test"), GATE], "Process completed with exit code 1.", False),
        ([CHECK, job("macos-latest", "cancelled", "Run make test"), GATE], TIMED_OUT, False),
        ([CHECK, MAC, REVIEW, GATE], SUPERSEDED, False),
        ([CHECK, MAC, REVIEW, GATE], STOPPED, False),
        # Cancelled while the gate waited for its runner, after no Mac had come.
        ([CHECK, MAC, REVIEW, job("ubuntu-latest", "cancelled")], NO_MAC, False),
        # The gate fails by itself when Dependabot's pull request skipped the Mac.
        ([CHECK, job("macos-latest", "skipped"), GATE], NO_MAC, False),
    ],
)
def test_a_push_is_rerun_only_for_a_missing_mac(tmp_path: Path, jobs: list[Json], note: str, *, reruns: bool) -> None:
    done, rerun = run_script(tmp_path, jobs, note=note)

    assert (done.returncode, rerun) == (0, reruns), done.stdout + done.stderr


@pytest.mark.parametrize(
    ("pulls", "reruns"),
    [
        ([pull()], True),
        ([pull(state="closed")], False),
        ([pull(head=NEWER)], False),
        ([pull(author="somebody")], False),
        ([], False),
    ],
)
def test_a_pull_request_is_rerun_only_while_it_is_dependabots_and_open(
    tmp_path: Path, pulls: list[Json], *, reruns: bool
) -> None:
    done, rerun = run_script(tmp_path, [CHECK, MAC, GATE], pulls=pulls)

    assert (done.returncode, rerun) == (0, reruns), done.stdout + done.stderr


def test_an_older_commit_of_main_is_left_alone(tmp_path: Path) -> None:
    done, rerun = run_script(tmp_path, [CHECK, MAC, GATE], head=NEWER)

    assert (done.returncode, rerun) == (0, False), done.stdout + done.stderr


def test_the_twentieth_attempt_is_the_last(tmp_path: Path) -> None:
    nineteenth, nineteenth_rerun = run_script(tmp_path / "nineteenth", [CHECK, MAC, GATE], attempt=19)
    twentieth, twentieth_rerun = run_script(tmp_path / "twentieth", [CHECK, MAC, GATE], attempt=20)

    assert (nineteenth.returncode, nineteenth_rerun) == (0, True)
    assert (twentieth.returncode, twentieth_rerun) == (0, False)
    assert "::warning::No Mac came in 20 attempts" in twentieth.stdout


@pytest.mark.parametrize(
    ("status", "code"),
    [("queued", 0), ("in_progress", 0), ("completed", 1), pytest.param("", 1, id="the status call fails too")],
)
def test_a_refused_rerun_fails_unless_somebody_else_started_it(tmp_path: Path, status: str, code: int) -> None:
    done, rerun = run_script(tmp_path, [CHECK, MAC, GATE], refused_as=status)

    assert (done.returncode, rerun) == (code, True), done.stdout + done.stderr


@pytest.mark.parametrize(
    ("unanswered", "pulls"),
    [
        ("actions/runs/5/attempts/1/jobs", None),
        ("check-runs/7/annotations", None),
        ("commits/heads/main", None),
        (f"commits/{SHA}/pulls", [pull()]),
    ],
)
def test_a_lookup_that_fails_is_no_reason_to_end_green(
    tmp_path: Path, unanswered: str, pulls: list[Json] | None
) -> None:
    done, rerun = run_script(tmp_path, [CHECK, MAC, GATE], pulls=pulls, unanswered=unanswered)

    assert done.returncode != 0, done.stdout
    assert not rerun


# GitHub runs a `workflow_run` file only from main, so a fault around the script would show only after a merge.
def test_it_starts_when_a_run_with_a_mac_job_ends_on_main_or_for_dependabot() -> None:
    with_a_mac = [
        workflow["name"]
        for workflow in WORKFLOWS.values()
        if any("macos" in str(job["runs-on"]) for job in workflow["jobs"].values())
    ]

    # YAML reads the key `on` as true.
    assert RERUN[True] == {
        "workflow_run": {"workflows": with_a_mac, "types": ["completed"], "branches": ["main", "dependabot/**"]}
    }


def test_it_looks_at_the_failed_run_that_started_it() -> None:
    run = "github.event.workflow_run"

    assert RERUN["jobs"]["rerun"]["if"] == f"{run}.conclusion == 'failure'"
    assert STEP["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "GH_REPO": "${{ github.repository }}",
        "RUN": f"${{{{ {run}.id }}}}",
        "ATTEMPT": f"${{{{ {run}.run_attempt }}}}",
        "EVENT": f"${{{{ {run}.event }}}}",
        "SHA": f"${{{{ {run}.head_sha }}}}",
        "MAX_ATTEMPTS": 20,
    }


def test_it_can_only_rerun_and_checks_nothing_out() -> None:
    assert RERUN["permissions"] == {}
    assert RERUN["jobs"].keys() == {"rerun"}
    assert RERUN["jobs"]["rerun"]["permissions"] == {"actions": "write"}
    assert [step.keys() for step in RERUN["jobs"]["rerun"]["steps"]] == [{"name", "env", "run"}]
