import re
from pathlib import Path

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def test_the_one_required_check_waits_for_every_job() -> None:
    jobs_block = WORKFLOW.read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", jobs_block, flags=re.MULTILINE)
    jobs = dict(zip(parts[1::2], parts[2::2], strict=True))
    needed = re.search(r"^    needs: \[([^\]]*)\]", jobs["gate"], flags=re.MULTILINE)
    assert needed is not None
    assert "name: CI gate" in jobs["gate"]
    assert sorted(needed[1].split(", ")) == sorted(jobs.keys() - {"gate"})
