"""Shared test setup for this folder: no provider keys and no network in any test.

The supported command runs this folder's tests in one pytest call of their own, from the repository root:

    PYTHONPATH=. python -B -m pytest -p no:cacheprovider report/planted_fault_study

Each study folder of the repository is tested in its own pytest call. The folders hold modules with the
same names (`score`, for one), and a Python process keeps one module per name. So when a pytest call
also names any path outside this folder (for example `pytest report tests`, the repository's single
verification command for Experiment 1), this folder collects no test, says so at the end of the run,
and the other folders' tests run exactly as they do without it. A call that names this folder, or a
file in it, together with a path outside it stops at once with a message, instead of failing on an
import.

Two inputs stay private until the results: the frozen cohort folder (protocol, roster and price bars)
and `design.json`. Code that needs one raises `cases.PrivateInputMissing`, which names the input. A
test that reaches it, in a fixture or in its own body, is reported as skipped with that reason only
when that input is really absent from this tree, so the folder's tests also run where neither input
exists. Where the input is present the exception is a failure: a test that makes the input look
absent (by pointing `cases.COHORT` elsewhere, for one) cannot hide a regression behind a skip. The
paths are read once, when this file is imported, before any test can change them. The cohort is
found by its registered protocol digest under outputs/human_audit (`cases.locate_cohort`), not
through `cases.COHORT`, so a wrong COHORT path in the source also fails rather than skips where the
tree holds the cohort (`test_cases_cohort_names_the_cohort_this_tree_holds` names the cause).

The `offline` fixture follows Experiment 1's conftest (report/human_free_study_v2/conftest.py). Tests
that need a served model string use `FAKE_SERVED`, the pair the offline provider reports: the model
alias itself, which the plan allows for an alias without a dated snapshot, and reasoning effort "none".
"""
import socket
from pathlib import Path

import pytest

import cases as case_module
import design as design_module
import prompts

HERE = Path(__file__).resolve().parent
PROVIDER_VARIABLES = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "ANTHROPIC_API_KEY",
    "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY",
)
TEST_KEY = "test-key-not-a-real-key"
FAKE_SERVED = prompts.ServedPair(model=prompts.MODEL_ALIAS, reasoning_effort="none")
PROVIDER_OPTIONS = ("seed", "notice", "ties", "plan", "usage", "delay", "served_model")
_LEFT_OUT = pytest.StashKey[bool]()


def _inside(path: Path) -> bool:
    return path == HERE or HERE in path.parents


def _named(config) -> list[Path]:
    """The paths the pytest call names (the invocation folder when it names none)."""
    base = Path(config.invocation_params.dir)
    return [(base / str(argument).split("::")[0]).resolve() for argument in config.args] or [base.resolve()]


def _this_folder_alone(config) -> bool:
    """Does the pytest call name this folder (or paths inside it) and nothing else?"""
    return all(_inside(path) for path in _named(config))


def pytest_collection(session):
    """Refuse a call that names this folder, or a file in it, together with a path outside it."""
    named = _named(session.config)
    if any(_inside(path) for path in named) and not all(_inside(path) for path in named):
        raise pytest.UsageError(
            f"This call names {HERE.name} together with paths outside it. The study folders hold modules with the same "
            f"names (score, for one), so run each folder in its own pytest call (see the docstring of "
            f"{HERE.name}/conftest.py).")


def pytest_ignore_collect(collection_path, config):
    """Collect nothing from this folder in a call that also names a path outside it."""
    if _inside(Path(collection_path).resolve()) and not _this_folder_alone(config):
        config.stash[_LEFT_OUT] = True
        return True
    return None


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if config.stash.get(_LEFT_OUT, False):
        terminalreporter.write_line(
            f"{HERE.name}: no test collected in this call, which also names paths outside the folder. Its tests run in "
            f"their own call: PYTHONPATH=. python -B -m pytest -p no:cacheprovider report/{HERE.name}")


# Where each private input lives in this tree, read before any test runs. A test may point the modules elsewhere;
# these paths stay what the tree holds. The cohort is first looked for by its registered protocol digest
# (`cases.locate_cohort`), which does not go through `cases.COHORT`: where the tree holds the cohort, a wrong COHORT
# path makes the tests that need it fail instead of skip. Where no folder has that digest, COHORT names the paths.
LOCATED_COHORTS = tuple(case_module.locate_cohort())
_COHORT_FOLDER = next((folder for folder in LOCATED_COHORTS if folder == case_module.COHORT),
                      LOCATED_COHORTS[0] if LOCATED_COHORTS else case_module.COHORT)
PRIVATE_INPUTS = {
    case_module.COHORT_INPUT: (_COHORT_FOLDER / "protocol.json", _COHORT_FOLDER / "protocol.sha256",
                               _COHORT_FOLDER / "private" / "market"),
    case_module.DESIGN_INPUT: (design_module.DESIGN_PATH,),
}


def private_input_present(name: str) -> bool:
    """Is this private input in the tree? Unknown names count as present, so their exceptions are never hidden."""
    paths = PRIVATE_INPUTS.get(name)
    return paths is None or all(Path(path).exists() for path in paths)


def skip_if_absent(missing: case_module.PrivateInputMissing) -> None:
    """Skip with the exception's reason when the input it names is absent from this tree; otherwise re-raise it."""
    if private_input_present(missing.private_input):
        raise missing
    pytest.skip(str(missing))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except case_module.PrivateInputMissing as missing:
        skip_if_absent(missing)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except case_module.PrivateInputMissing as missing:
        skip_if_absent(missing)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in PROVIDER_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def refuse(*args, **kwargs):
        raise RuntimeError("Network access is blocked in the study tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture(scope="session")
def cases():
    return case_module.clean_cases()


@pytest.fixture(scope="session")
def design():
    return design_module.load_design()[0]


@pytest.fixture(scope="session")
def versions(design, cases):
    return design_module.versions(design, cases)


def fake_sdk(collector, provider):
    import httpx

    from client import build_sdk

    return build_sdk(TEST_KEY, collector, transport=httpx.MockTransport(provider))


@pytest.fixture
def make_collector(tmp_path):
    """Build a collector on a temporary folder with the offline provider behind the real SDK.

    Keyword arguments named in PROVIDER_OPTIONS go to the provider; `folder`, `cap_usd` and `pauses`
    are this fixture's own; every other keyword argument goes to the collector unchanged."""
    def make(*, folder="run", cap_usd=prompts.RUN_CAP_USD, pauses=None, **options):
        from client import Collector
        from fake_provider import FakeProvider

        provider_options = {name: options.pop(name) for name in PROVIDER_OPTIONS if name in options}
        provider = FakeProvider(**{"served_model": FAKE_SERVED.model, **provider_options})
        pause = (lambda seconds: pauses.append(seconds)) if pauses is not None else (lambda seconds: None)
        collector = Collector(tmp_path / folder, cap_usd=cap_usd, pause=pause,
                              **{name: value for name, value in options.items() if value is not None})
        collector.sdk = fake_sdk(collector, provider)
        return collector, provider
    return make


@pytest.fixture
def stage1_requests(versions):
    """Stage 1 requests of the first 40 clean cases, role A."""
    return [{"key": prompts.request_key("1", v["case_id"], v["version"], "strategy_a"), "stage": "1",
             "kwargs": prompts.build("1", "strategy_a", v["packet"])} for v in versions[:40]]
