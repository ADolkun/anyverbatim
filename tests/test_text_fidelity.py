import pytest

from anyverbatim.text.fidelity import (
    MAX_PROBLEMS,
    MAX_REPEAT_UNITS,
    Fidelity,
    collapse,
    measure,
    problems,
)
from anyverbatim.text.guards import amount_words, direction_words, latin_words, negations

VERBATIM = (
    "So, I I think the, the main thing is, you know, we shipped it in March, and it was, like, it was about 40% "
    "faster. Not, not on every query though."
)
EDITED = (
    "I think the main thing is that we shipped it in March, and it was about 40% faster. Not on every query, though."
)
LONG = (
    "We looked at the quarterly budget and the hiring plan for the engineering group, and the main concern was "
    "the slow rollout of the new billing service across the three regional offices before the audit."
)


@pytest.mark.parametrize(
    ("verbatim", "edited"),
    [
        pytest.param(VERBATIM, EDITED, id="english-example"),
        pytest.param(
            "and then we, we moved the whole team to the", "and then we moved the whole team to the", id="fragment"
        ),
        pytest.param(
            "然后那个，我们我们三月份就是说上线了，然后速度大概快了40%吧，不过不是每个查询都这样。",
            "我们三月份上线了，速度大概快了40%吧，不过不是每个查询都这样。",
            id="mandarin-example",
        ),
        pytest.param("two, two problems", "two problems", id="number-stutter"),
        pytest.param("I I think we should go", "I think we should go", id="word-stutter"),
        pytest.param("我们我们应该走了", "我们应该走了", id="cjk-stutter"),
        pytest.param("I don't, I don't think so", "I don't think so", id="phrase-stutter"),
        pytest.param("Yeah, yeah, yeah.", "Yeah.", id="triple-backchannel"),
        pytest.param(
            "the problem we saw was cost", "the problem that we saw was the cost", id="grammar-adds-function-words"
        ),
        pytest.param("he said it wasnt hard", "he said it was not hard", id="contraction-expanded"),
        pytest.param("we are gonna go", "we are going to go", id="colloquial-form"),
        pytest.param("the deadlines moved", "the deadline moved", id="plural"),
        pytest.param("Acme's team won", "Acme team won", id="possessive-name"),
        pytest.param("okay we shipped it", "We shipped it.", id="okay"),
        pytest.param("so we shipped it", "We shipped it.", id="so"),
        pytest.param("well we shipped it", "We shipped it.", id="well"),
        pytest.param("we actually shipped it", "We shipped it.", id="actually"),
        pytest.param("we really shipped it", "We shipped it.", id="really"),
        pytest.param("we just shipped it", "We shipped it.", id="just"),
        pytest.param("we basically shipped it, honestly", "We shipped it.", id="basically-honestly"),
        pytest.param("it was you know a mess, I mean a real mess", "It was a mess, a real mess.", id="filler-phrases"),
        pytest.param("um uh we shipped it", "We shipped it.", id="hesitations"),
        pytest.param("那个就是说我们上线了其实还不错", "我们上线了还不错", id="mandarin-fillers"),
        pytest.param(
            "我们应该先做这个，对不对，再做那个", "我们应该先做这个，再做那个", id="tag-question-not-negation"
        ),
        pytest.param("是不是我们该走了", "我们该走了", id="tag-question-leading"),
        pytest.param("it went up and then sit down", "it went up and then sit down.", id="particles"),
        pytest.param("买了 BRK.B 和 NVDA", "买了 BRK.B 和 NVDA。", id="symbols-kept"),
        pytest.param("a well-known tool", "a well known tool", id="hyphenated-word"),
        pytest.param("yeah", "Yeah.", id="backchannel"),
    ],
)
def test_faithful_edit_passes(verbatim: str, edited: str) -> None:
    assert problems(verbatim, edited) == ()


@pytest.mark.parametrize(
    ("verbatim", "edited", "named"),
    [
        pytest.param("not sure it's not", "sure it's not", "dropped a negation (not)", id="non-adjacent-not"),
        pytest.param("we paid 25% more", "we paid more", "dropped the number 25%", id="dropped-number"),
        pytest.param("we paid more", "we paid 30 more", "added the number 30", id="added-number"),
        pytest.param("we paid 25% more", "we paid 52% more", "added the number 52%", id="changed-number"),
        pytest.param("we paid fifty dollars", "we paid 50 dollars", "wrote fifty as 50", id="respelled-number"),
        pytest.param("we have one problem here", "we have problem here", "dropped the number one", id="dropped-one"),
        pytest.param("it was the second try", "it was the try", "dropped the number second", id="dropped-ordinal"),
        pytest.param("十几个人来了", "十个人来了", "added the number 十个", id="approximate-cjk-number"),
        pytest.param("三四个人来了", "三个人来了", "dropped the number 四", id="range-cjk-number"),
        pytest.param("we shipped Acme in March", "we shipped in March", "dropped the name Acme", id="dropped-name"),
        pytest.param(
            "we shipped it in March", "we shipped it in March for Acme", "added the name Acme", id="added-name"
        ),
        pytest.param(
            "we shipped Acme in March", "we shipped Acmi in March", "added the name Acmi", id="respelled-name"
        ),
        pytest.param("buy BRK.B now", "buy now", "dropped the symbol BRK.B", id="dropped-symbol"),
        pytest.param("we shipped it", "we did not ship it", "added a negation (not)", id="added-negation"),
        pytest.param("我们上线了", "我们没上线了", "added a negation (没)", id="added-cjk-negation"),
        pytest.param("prices rose in March", "prices fell in March", "added a direction word (fell)", id="rose-fell"),
        pytest.param(
            "prices rose in March", "prices fell in March", "dropped a direction word (rose)", id="rose-dropped"
        ),
        pytest.param("we should buy it", "we should sell it", "dropped a direction word (buy)", id="buy-sell"),
        pytest.param("I think we should go", "we should go", 'dropped "i think"', id="dropped-i-think"),
        pytest.param("it took about ten days", "it took ten days", 'dropped "about"', id="dropped-about"),
        pytest.param("it took at least ten days", "it took ten days", 'dropped "at least"', id="dropped-at-least"),
        pytest.param("we only shipped it", "we shipped it", 'dropped "only"', id="dropped-only"),
        pytest.param("花了大概一个月", "花了一个月", "大概", id="dropped-cjk-hedge"),
        pytest.param("花了一个月左右", "花了一个月", "左右", id="dropped-zuoyou"),
        pytest.param("至少花了一个月", "花了一个月", "至少", id="dropped-zhishao"),
        pytest.param("we shipped it", "we probably shipped it", 'added "probably"', id="added-qualifier"),
        pytest.param(
            "we reviewed the budget plan and then we discussed the hiring schedule carefully",
            "we reviewed the budget plan",
            "left out content words: discussed, hiring, schedule, carefully",
            id="dropped-clause",
        ),
        pytest.param(
            "we reviewed the budget plan",
            "we reviewed the budget plan and then we discussed the hiring schedule carefully",
            "added content words: discussed, hiring, schedule, carefully",
            id="added-sentence",
        ),
        pytest.param(
            "and then we, we moved the whole team to the",
            "and then we moved the whole team to the new office.",
            "added content words: new, office",
            id="completed-fragment",
        ),
        pytest.param(LONG, "We looked at the budget.", "too short: 12% of the original", id="too-short"),
        pytest.param("we shipped it", "we shipped it " + "and " * 10, "too long", id="too-long"),
        pytest.param("我们上线了这个功能", "We shipped the feature", "changed script or translated", id="zh-to-en"),
        pytest.param("We shipped the feature", "我们上线了这个功能", "changed script or translated", id="en-to-zh"),
        pytest.param("we shipped it", "S2: we shipped it", "starts with a speaker label", id="label-echo"),
        pytest.param(
            "we shipped it", "**Speaker 1:** we shipped it", "starts with a speaker label", id="bold-label-echo"
        ),
        pytest.param("we shipped it", "we **shipped** it", 'added the markup character "*"', id="markup"),
        pytest.param("we shipped it", "we shipped\nit", "not one line", id="newline"),
        pytest.param("we shipped it", "   ", "empty", id="empty"),
    ],
)
def test_unfaithful_edit_names_the_problem(verbatim: str, edited: str, named: str) -> None:
    assert any(named in problem for problem in problems(verbatim, edited)), problems(verbatim, edited)


def test_an_echoed_label_is_fine_when_the_speaker_said_it() -> None:
    assert problems("S2: that was a label", "S2: that was a label.") == ()


def test_markup_the_speaker_used_is_fine() -> None:
    assert problems("press the # key", "Press the # key.") == ()


def test_problems_are_capped() -> None:
    verbatim = "buy 1 2 3 4 5 6 7 8 9 shares of Acme, Beta, Gamma, Delta now, but not later"
    found = problems(verbatim, "ok")
    assert len(found) == MAX_PROBLEMS
    assert len(problems(verbatim, "ok")) <= MAX_PROBLEMS


def test_many_missing_words_are_listed_with_a_count() -> None:
    verbatim = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    (problem,) = problems(verbatim, "alpha")
    assert problem == "left out content words: bravo, charlie, delta, echo, foxtrot (+4 more)"


@pytest.mark.parametrize("size", range(1, MAX_REPEAT_UNITS + 1))
def test_a_repeat_up_to_the_limit_may_lose_its_first_copy(size: int) -> None:
    unit = " ".join(["not", "a", "b", "c"][:size])
    verbatim = f"{unit}, {unit} sure"
    assert collapse(verbatim) == f"{unit} sure"
    assert problems(verbatim, f"{unit} sure") == ()


def test_a_repeat_over_the_limit_stays() -> None:
    unit = " ".join(["not", "a", "b", "c", "d", "e"][: MAX_REPEAT_UNITS + 1])
    verbatim = f"{unit}, {unit} sure"
    assert collapse(verbatim) == verbatim
    assert any("dropped a negation" in p for p in problems(verbatim, f"{unit} sure"))


@pytest.mark.parametrize(
    ("text", "collapsed"),
    [
        ("two, two problems", "two problems"),
        ("I don't, I don't think so", "I don't think so"),
        ("Yeah, yeah, yeah.", "yeah."),
        ("Not... not sure", "not sure"),
        ("我们我们三月", "我们三月"),
        ("a b a b a b", "a b"),
        ("the cat sat, the dog sat", "the cat sat, the dog sat"),
        ("not sure it's not", "not sure it's not"),
        ("it is it is", "it is"),
        ("", ""),
    ],
)
def test_collapse(text: str, collapsed: str) -> None:
    assert collapse(text) == collapsed


def test_collapse_cascades_after_a_cut() -> None:
    assert collapse("a b a a b") == "a b"


@pytest.mark.parametrize(
    ("verbatim", "edited"),
    [
        pytest.param("back in twenty twenty-two", "back in twenty-two", id="year"),
        pytest.param("The vote was 5-5.", "The vote was 5.", id="score"),
        pytest.param("a fifty-fifty call", "a fifty call", id="hyphenated-word"),
        pytest.param("ends in seven seven", "ends in seven", id="bare-space"),
        pytest.param("The match ended 1-1.", "The match ended 1.", id="digit-score"),
    ],
)
def test_a_deliberate_repeated_number_is_not_a_stutter(verbatim: str, edited: str) -> None:
    assert any("number" in problem for problem in problems(verbatim, edited)), problems(verbatim, edited)


@pytest.mark.parametrize(
    ("verbatim", "edited"),
    [
        pytest.param("三，三个人来了", "三个人来了", id="cjk-comma"),
        pytest.param("we paid 5... 5 dollars", "we paid 5 dollars", id="ellipsis"),
        pytest.param("we paid 5 - 5 dollars", "we paid 5 dollars", id="spaced-dash"),
        pytest.param("it was five—five times", "it was five times", id="em-dash"),
        pytest.param("it was five，five times", "it was five times", id="full-width-comma"),
    ],
)
def test_a_number_repeated_across_a_pause_is_a_stutter(verbatim: str, edited: str) -> None:
    assert problems(verbatim, edited) == ()


@pytest.mark.parametrize(
    ("verbatim", "edited"),
    [
        pytest.param("我们有两两个问题", "我们有两个问题", id="two"),
        pytest.param("大概五五十个人", "大概五十个人", id="fifty"),
        pytest.param("它涨了百分之五五", "它涨了百分之五", id="percent"),
        pytest.param("一共三百三百个人", "一共三百个人", id="two-character-run"),
    ],
)
def test_a_doubled_cjk_numeral_may_lose_its_first_copy(verbatim: str, edited: str) -> None:
    assert problems(verbatim, edited) == ()


def test_a_cjk_numeral_repeat_across_a_space_stays() -> None:
    assert any("number" in problem for problem in problems("三 三个人来了", "三个人来了"))


@pytest.mark.parametrize(
    ("verbatim", "edited"),
    [
        pytest.param("Nobody objected", "Everybody objected", id="nobody"),
        pytest.param("None of the tests passed", "All of the tests passed", id="none"),
        pytest.param("We found nothing there", "We found something there", id="nothing"),
        pytest.param("It is nowhere to be seen", "It is everywhere to be seen", id="nowhere"),
        pytest.param("No one objected", "Someone objected", id="no-one"),
        pytest.param("Neither side objected", "Either side objected", id="neither"),
        pytest.param("Revenue increased", "Revenue decreased", id="increase"),
        pytest.param("Costs are decreasing", "Costs are increasing", id="decrease"),
        pytest.param("We gained share", "We lost share", id="gain"),
        pytest.param("We took a loss", "We took a gain", id="loss"),
    ],
)
def test_a_one_word_swap_of_a_negative_or_amount_word_fails(verbatim: str, edited: str) -> None:
    assert any("negation" in p or "direction" in p for p in problems(verbatim, edited)), problems(verbatim, edited)


def test_negative_pronouns_and_amount_words_may_be_respelled_in_form() -> None:
    assert problems("Nobody came, nobody said", "Nobody came, nobody said.") == ()
    assert problems("Revenue increased", "Revenue is increasing") == ()


def test_every_copy_beyond_the_second_may_go_too() -> None:
    assert problems("two, two, two problems", "two problems") == ()
    assert problems("two, two problems", "problems") != ()


def test_direction_ignores_particles_and_stance_characters() -> None:
    assert direction_words("很多人 多少钱 set up, sit down, 看多") == []


def test_direction_reads_buy_sell_and_moves() -> None:
    assert direction_words("We Bought it, then prices rose and 跌了, sold") == [
        ("buy", "bought"),
        ("rise", "rose"),
        ("fall", "跌"),
        ("sell", "sold"),
    ]


def test_amount_words_are_the_english_ones_with_their_side() -> None:
    assert amount_words("Increased, then Decreases; gains and Losses, 很多 空 增加") == [
        ("increase", "increased"),
        ("decrease", "decreases"),
        ("gain", "gains"),
        ("loss", "losses"),
    ]


def test_negations_fold_case_and_apostrophes() -> None:
    assert negations("Don’t, NOT, 不是, 没有") == ["don't", "not", "不", "没"]


def test_latin_words_skip_bare_numbers() -> None:
    assert [w[0] for w in latin_words("buy 40 BRK.B e-mail Q2")] == ["buy", "BRK.B", "e-mail", "Q2"]


def test_a_capitalised_filler_is_not_a_name() -> None:
    assert problems("we left, Actually, Maybe later", "we left, maybe later") == ()


def test_measure_reports_the_numbers() -> None:
    fidelity = measure(LONG, "We looked at the budget and the hiring plan across the three regional offices.")
    assert isinstance(fidelity, Fidelity)
    assert fidelity.length_ratio < 0.5
    assert fidelity.structure == ()
    assert fidelity.protected == ()
    assert "rollout" in fidelity.missing
    assert 0.0 < fidelity.recall < 1.0
    assert fidelity.added == ()


def test_measure_of_an_unedited_paragraph_is_perfect() -> None:
    fidelity = measure(LONG, LONG)
    assert (fidelity.length_ratio, fidelity.recall, fidelity.script_shift) == (1.0, 1.0, 0.0)
    assert fidelity.missing == fidelity.added == fidelity.protected == ()


def test_measure_of_an_empty_edit_says_so() -> None:
    fidelity = measure(LONG, "")
    assert fidelity.structure == ("empty",)
    assert fidelity.length_ratio == 0.0


def test_recall_without_content_words_is_one() -> None:
    assert measure("um yeah", "Yeah.").recall == 1.0
