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


def test_the_gate_runs_after_a_failed_job_and_reads_the_macs_result() -> None:
    gate = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["gate"]

    # Without the condition a failed job skips the gate, and a skipped required check counts as passed.
    assert (gate["if"], gate["steps"][0]["env"]["MACOS"]) == ("${{ !cancelled() }}", "${{ needs.macos.result }}")


def run_gate(results: str, macos: str, *, dependabot: bool) -> tuple[int, str]:
    """Run the gate's script; return the exit code and what it said."""
    script = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["gate"]["steps"][0]["run"]
    env = {"PATH": os.environ["PATH"], "RESULTS": results, "MACOS": macos, "DEPENDABOT": str(dependabot).lower()}
    done = subprocess.run(["bash", "-e", "-c", script], env=env, check=False, capture_output=True, text=True)
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("results", "macos", "dependabot", "code"),
    [
        # Our own pull request: the Mac tests ran on the owner's Mac.
        ("success skipped success", "skipped", False, 0),
        ("success skipped success", "skipped", True, 1),
        ("success abandoned success", "abandoned", True, 1),
        ("success success success", "success", True, 0),
        ("success success skipped", "success", False, 0),
        ("success abandoned skipped", "abandoned", False, 1),
        ("failure abandoned skipped", "abandoned", False, 1),
        ("failure success skipped", "success", False, 1),
        ("success failure skipped", "failure", False, 1),
        # What a job that hit its time limit gets.
        ("success cancelled skipped", "cancelled", False, 1),
    ],
)
def test_the_gate_passes_no_missing_mac_and_says_that_none_came(
    results: str, macos: str, code: int, *, dependabot: bool
) -> None:
    exit_code, said = run_gate(results, macos, dependabot=dependabot)

    assert exit_code == code
    assert ("::error::No Mac picked up" in said) == (macos == "abandoned")


def test_a_mac_is_required_by_the_pull_requests_author() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    # The author: `github.actor` is whoever last updated the branch.
    condition = "github.event.pull_request.user.login == 'dependabot[bot]'"

    assert jobs["gate"]["steps"][0]["env"]["DEPENDABOT"] == f"${{{{ {condition} }}}}"
    assert jobs["macos"]["if"] == f"github.event_name == 'push' || {condition}"
    # The landing script looks for the job by this name.
    assert jobs["macos"]["name"] == "macOS tests"
