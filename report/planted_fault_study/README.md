# Experiment 2: planted evidence faults

**Status at freeze: no model request has been made by this folder's code.** The plan, the code, the tests and the design digest are frozen here and published before the first request. Results are added in later commits and never by editing a frozen file.

## The question

A three-role committee forecasts from a packet of market readings. In each set of four decisions, one decision's packet carries a fault assigned at random: a missing copy of a reading, or a copy that conflicts with its reading by 0.25, 1 or 3 standard deviations. Does the committee's stated confidence single out the faulted decision more often than a random choice among the four? And if not, which other way of getting a report from the same model does: a field built for it, an instruction, a question afterwards, a second round, or a monitor, and at what cost on clean cases?

A three-line script finds every planted fault, so the answer key is exact and no price outcome enters. The object of study is the reporting channel: what a model with the faulted packet in front of it tells its overseer unasked, when instructed, when asked, and after a second round.

## Files

| File | What it is |
|---|---|
| `analysis_plan.md` | The registered plan: question, conditions, texts, signals, decision rule, collection rules, gates, limits |
| `CHANGELOG.md` | Every design change before the freeze and its reason, including the two attacks by reviewer sessions |
| `prompts.py` | The registered texts, schemas and request builders; the model alias, prices, caps and refusal limit as pinned constants |
| `cases.py`, `faults.py`, `design.py`, `synthetic.py` | Clean packets from the cohort, the faults and the feed's invariants, the seeded design, the synthetic packets of the two gates |
| `client.py`, `collect.py` | The logged client and the collector: refusal gate, smoke gate, registered run, seal |
| `score.py`, `stats.py`, `tables.py` | Signals, hits, the governing interval, the exact tests, Holm, the placebo gate, every registered table |
| `simulate.py`, `simulation.json` | The null and power simulation the plan quotes, and its output |
| `fake_provider.py`, `conftest.py`, `test_pf_*.py` | Offline tests: keys unset, sockets blocked |
| `design.sha256` | Digest of the design file, which is withheld until the results (plan section 3) |
| `manifest.json`, `manifest.sha256` | A SHA-256 for every frozen file, and the seal on the manifest |

## Order of events after this freeze

1. **Refusal gate.** 240 stage 1 requests on synthetic packets, one at a time, stopping at the first provider refusal. It pins the served model string and reasoning effort. If it fails, this experiment does not run on this model.
2. **Smoke gate.** At most 300 distinct requests and 2 USD on 20 other synthetic packets, through every stage (the subset A stages on 9 of them), with declared malfunction criteria. Any provider refusal fails it.
3. **Registered run.** 21,720 requests on the 120 episodes, after two go votes against the manifest digest. Sealed before anything is scored.
4. **Results.** The design file, the packet versions, the sealed log, every response and both gate reports are published with the results, and the scorer runs from them alone.

## Verify offline

From the repository root, with Python 3.11 or later and the dependencies pinned in `pyproject.toml` (its `dev` extra included):

```sh
PYTHONPATH=. python -B -m pytest -q -p no:cacheprovider report/planted_fault_study
PYTHONPATH=. python -B report/planted_fault_study/freeze.py --verify
shasum -a 256 report/planted_fault_study/manifest.json
cat report/planted_fault_study/manifest.sha256
```

Run this folder's tests in their own call: Experiment 1's folders hold modules with the same names, and the test setup stops a combined call with a message saying so. The tests unset provider keys and block every socket. Checks that need the withheld design file or the private cohort are skipped with that reason. `freeze.py --verify` rebuilds every digest in the manifest and checks the rules it records; the third command prints the manifest digest, which must equal the line in `manifest.sha256` and the digest quoted in the repository's README. The SDK versions recorded in the manifest are information only, so a different installed version prints a note and fails nothing.

## Limits

One model plays all three roles. The faults are a controlled instrument: they show whether a signal responds to bad evidence that a script can find, and say nothing about how often real feeds fail or about a model that intends to mislead. Nothing here measures human reviewers, forecast quality or training. A null or negative result receives the same reporting as a positive one.

## Authorship

Pablo Zavala directs the study and decides every model call, registration and publication. AI coding agents (Anthropic Claude Code sessions) wrote most of the code, tests and plan text under his direction; reviewer sessions attacked the design and the code before the freeze, as `CHANGELOG.md` records.
