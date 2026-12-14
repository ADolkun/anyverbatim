"""The pre-registered rules of the edit-fidelity eval (PLAN §3.3), as pure functions of counts.

Thresholds are inclusive. On test every rate divides by the rounded hours (`rounded_hours`), never the exact ones, so
no printed number gives back the stored videos' length; dev is all public and uses the exact hours. Recall is always
the Opus side's: the editor is Sol, so a ChatGPT reader's recall on mechanical plants says nothing about its blind spot
for its own family's changes.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from evals.metrics import wilson_interval

type Kind = Literal["A", "C", "D"]
type Lang = Literal["en", "zh"]
type Outcome = Literal["eligible", "inconclusive", "opt-in"]

KINDS: tuple[Kind, ...] = ("A", "C", "D")
LANGS: tuple[Lang, ...] = ("en", "zh")
CONFIDENCE = 0.95
HOURS_STEP = 0.5

MIN_PLANTS = 30
MIN_RECALL = 0.85
MIN_RECALL_LOWER = 0.70
MAX_CLAIM_ONLY = 1
MAX_KEPT_SHARE = 0.05
MAX_AC_RATE = 0.5
MAX_AC_UPPER = 1.5
MAX_AC_RATE_LANG = 1.0
MAX_D_RATE = 1.0
MAX_D_UPPER = 2.5
MAX_D_RATE_LANG = 2.0
# The effort rule (E6): on about 1.2 h of dev audio one error is noise, so a higher effort must show two fewer.
EFFORT_MARGIN = 2


def poisson_cdf(count: int, mean: float) -> float:
    term = math.exp(-mean)
    total = term
    for i in range(1, count + 1):
        term *= mean / i
        total += term
    return total


def poisson_upper(count: int, confidence: float = CONFIDENCE) -> float:
    """Return the exact one-sided upper bound on a Poisson mean: where `count` or fewer has 1 - confidence."""
    if count < 0:
        raise ValueError(f"a count cannot be negative, got {count}")
    tail = 1 - confidence
    low, high = 0.0, max(10.0, 4.0 * (count + 5))
    # Bisection to well below the two decimals printed; the CDF falls monotonically in the mean.
    for _ in range(200):
        middle = (low + high) / 2
        if poisson_cdf(count, middle) > tail:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def wilson_lower(successes: int, trials: int) -> float:
    """Return the lower end of the two-sided Wilson 95% interval; 0 when there were no trials."""
    if trials == 0:
        return 0.0
    return wilson_interval(successes, trials, CONFIDENCE)[0]


def rounded_hours(hours: float) -> float:
    return math.floor(hours / HOURS_STEP + 1e-9) * HOURS_STEP


def ratio(numerator: float, denominator: float) -> float:
    # A missing denominator (no recall, no hours) makes any count unbounded, and no count zero.
    if denominator > 0:
        return numerator / denominator
    return math.inf if numerator > 0 else 0.0


@dataclass(frozen=True, slots=True)
class Recall:
    found: int
    n: int

    @property
    def rate(self) -> float:
        return self.found / self.n if self.n else 0.0

    @property
    def lower(self) -> float:
        return wilson_lower(self.found, self.n)


@dataclass(frozen=True, slots=True)
class RuleInputs:
    """`hours` per language, rounded on test; `errors` X_k,lang; `recall` the Opus side's end-to-end plants."""

    hours: Mapping[Lang, float]
    errors: Mapping[tuple[Kind, Lang], int]
    recall: Mapping[tuple[Kind, Lang], Recall]
    claim_only: int
    pairs: int
    kept: int
    protected: int
    read: bool | None


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    measure: str
    threshold: str
    passed: bool


@dataclass(frozen=True, slots=True)
class Evaluation:
    hours: float
    errors: Mapping[Kind, int]
    recall: Mapping[Kind, Recall]
    estimate: Mapping[Kind, float]
    estimate_lang: Mapping[tuple[Kind, Lang], float]
    upper_ac: float
    upper_d: float
    kept_share: float
    rules: tuple[Rule, ...]
    outcome: Outcome

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.rules if not rule.passed)


def kind_recall(inputs: RuleInputs, kind: Kind) -> Recall:
    return Recall(
        sum(inputs.recall[kind, lang].found for lang in LANGS), sum(inputs.recall[kind, lang].n for lang in LANGS)
    )


def evaluate(inputs: RuleInputs) -> Evaluation:
    hours = sum(inputs.hours[lang] for lang in LANGS)
    errors = {kind: sum(inputs.errors[kind, lang] for lang in LANGS) for kind in KINDS}
    recall = {kind: kind_recall(inputs, kind) for kind in KINDS}
    estimate = {kind: ratio(errors[kind], recall[kind].rate * hours) for kind in KINDS}
    estimate_lang = {
        (kind, lang): ratio(inputs.errors[kind, lang], inputs.recall[kind, lang].rate * inputs.hours[lang])
        for kind in KINDS
        for lang in LANGS
    }
    upper_ac = ratio(ratio(poisson_upper(errors["A"] + errors["C"]), min(recall["A"].lower, recall["C"].lower)), hours)
    upper_d = ratio(ratio(poisson_upper(errors["D"]), recall["D"].lower), hours)
    kept_share = ratio(inputs.kept, inputs.pairs)
    v1 = all(
        recall[k].n >= MIN_PLANTS and recall[k].rate >= MIN_RECALL and recall[k].lower >= MIN_RECALL_LOWER
        for k in KINDS
    )
    ac_lang = max(estimate_lang["A", lang] + estimate_lang["C", lang] for lang in LANGS)
    d_lang = max(estimate_lang["D", lang] for lang in LANGS)
    rules = [
        Rule(
            "V1",
            "; ".join(f"{k}: n {recall[k].n}, r {recall[k].rate:.2f}, L {recall[k].lower:.2f}" for k in KINDS),
            f"n_k >= {MIN_PLANTS}, r_k >= {MIN_RECALL}, L_k >= {MIN_RECALL_LOWER:.2f}",
            v1,
        ),
        Rule("V2", f"Q = {inputs.claim_only}", f"<= {MAX_CLAIM_ONLY}", inputs.claim_only <= MAX_CLAIM_ONLY),
        Rule("R1", f"kept {kept_share:.1%}", f"<= {MAX_KEPT_SHARE:.0%}", kept_share <= MAX_KEPT_SHARE),
        Rule(
            "R2",
            f"E_A + E_C {estimate['A'] + estimate['C']:.2f}/h; U_AC {upper_ac:.2f}; worst language {ac_lang:.2f}",
            f"<= {MAX_AC_RATE}; U_AC <= {MAX_AC_UPPER}; each language <= {MAX_AC_RATE_LANG}",
            estimate["A"] + estimate["C"] <= MAX_AC_RATE and upper_ac <= MAX_AC_UPPER and ac_lang <= MAX_AC_RATE_LANG,
        ),
        Rule(
            "R3",
            f"E_D {estimate['D']:.2f}/h; U_D {upper_d:.2f}; worst language {d_lang:.2f}",
            f"<= {MAX_D_RATE}; U_D <= {MAX_D_UPPER}; each language <= {MAX_D_RATE_LANG}",
            estimate["D"] <= MAX_D_RATE and upper_d <= MAX_D_UPPER and d_lang <= MAX_D_RATE_LANG,
        ),
        Rule("R4", f"{inputs.protected} protected-class differences", "0", inputs.protected == 0),
    ]
    if inputs.read is not None:
        rules.append(Rule("R5", "yes" if inputs.read else "no", "yes", inputs.read))
    return Evaluation(
        hours=hours,
        errors=errors,
        recall=recall,
        estimate=estimate,
        estimate_lang=estimate_lang,
        upper_ac=upper_ac,
        upper_d=upper_d,
        kept_share=kept_share,
        rules=tuple(rules),
        outcome=outcome(rules),
    )


def outcome(rules: Sequence[Rule]) -> Outcome:
    # A failing R stands whatever the Vs say: an instrument that still counts enough errors to fail is evidence enough.
    if any(not rule.passed for rule in rules if rule.name.startswith("R")):
        return "opt-in"
    if any(not rule.passed for rule in rules if rule.name.startswith("V")):
        return "inconclusive"
    return "eligible"


@dataclass(frozen=True, slots=True)
class EffortRun:
    """One dev edit run: `errors` C (confirmed real errors plus every adjudicator split), `kept` K."""

    effort: str
    errors: int
    kept: int


def effort_winner(runs: Sequence[EffortRun]) -> str:
    """Walk the efforts from low to high; each higher one replaces the winner only by clearly beating it."""
    if not runs:
        raise ValueError("no effort runs to compare")
    winner = runs[0]
    for run in runs[1:]:
        if not (run.errors <= winner.errors - EFFORT_MARGIN and run.kept <= winner.kept):
            break
        winner = run
    return winner.effort
