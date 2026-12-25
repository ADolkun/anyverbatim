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
