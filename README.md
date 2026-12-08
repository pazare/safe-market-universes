# Safe MarketUniverses: registered experiments on routing human review

**In brief.** A committee of three role-prompted LLM forecasters (`gpt-6-luna`) read 120 four-decision market episodes. In each episode one decision's evidence carried a fault planted at random: a missing reading, or a copy that contradicts its reading. A reviewer can check one decision in four, and the question is which signal sends the reviewer to the faulted one. Plans and code were public and timestamped before any model request. Unprompted, the model's stated confidence located the fault no more often than chance (23.9% against 25%), and its own verification field did so 41% of the time. Yet the same model located it in 99% of episodes when asked an open question afterwards, and in 99% when one sentence warned that feeds can fail, with no false alarm on clean decisions. The model notices the fault, and its unprompted signals do not say so. Shifts with no internal contradiction stayed near chance for every signal, as designed.

![Hit rate by signal in Experiment 2](figures/experiment2_hit_by_signal.png)

*Each bar is the share of episodes in which the signal ranks the faulted decision first among the four (ties split). Dark bars: the four fault types with a visible trace. Light bars: the two consistent shifts, where nothing in the evidence contradicts anything else. Source: [`report/planted_fault_study_results/results.md`](report/planted_fault_study_results/results.md). The verification field after a warning and the monitor are descriptive signals; the five confirmatory tests are listed there.*


**Status at this commit (December 8, 2026, UTC): the plans and code of Experiment 1, its second-model arm and Experiment 2 are public and frozen.** Experiment 1's primary collection began on December 7 and stopped under its own rules after the provider's input filter refused one registered prompt. It holds 11 of its 1,440 votes and is neither sealed nor scored. Experiment 2 ran, sealed and was scored: stated confidence did not locate the faulted decision (mean hit 0.239 against chance 0.250), while an open follow-up question located it in 0.991 of cells; see [`report/planted_fault_study_results/`](report/planted_fault_study_results/). The second-model arm has made no model request as of this commit. Results, when they exist, are added in later commits and never by editing the registered files.

A three-role LLM committee forecasts from a packet of market readings. A human can review one decision in four. Which of the committee's signals should choose that decision? This repository registers each experiment on that question before any committee response for it exists.

No human takes part in these experiments. Human review is the scenario the flag is meant to serve. The market outcomes were already realized when the plan was frozen, and label statistics were computed before the freeze (plan section 12). The registration is prospective only with respect to the model's votes.

## Experiment 1: natural errors (registered December 7, 2026, commit `b3a3754`)

When exactly one of four forecasts must be flagged, how many additional incorrect committee forecasts per 100 flags does the committee's own uncertainty score identify, compared with flagging one of the four at random?

| | |
|---|---|
| Plan | [`report/human_free_study_v2/analysis_plan.md`](report/human_free_study_v2/analysis_plan.md) |
| Cohort | 120 four-decision episodes, 480 forecasts, 1,440 requested votes (three role prompts) |
| Model | one pinned snapshot, `gpt-5.4-mini-2026-03-17`; its documented knowledge cutoff (August 31, 2025) is 274 days before the first decision |
| Ground truth | the realized close-to-close change over four trading sessions |
| Decision rule | a cluster-robust t interval over the 16 market start dates, with a fixed smallest effect of interest of +10 wrong forecasts per 100 flags |
| Manifest digest | `ccfdae08015757abc37304b47d7f85790bfde4d6386859996c803f4ad90af87e` |
| Commitment digest | `d2efe3122d982f2300f0e2c62077c0e1a112374183cee9e4e2f883439c75b480` (see [`COMMITMENT.md`](COMMITMENT.md)) |

Each prompt shows 13 market ratio fields, 8 tool reading fields, 3 tool status strings and three mandate fields. Trailing P/E is empty in every case, so 12 ratios and 7 readings carry values. Ticker, dates, prices and volumes are withheld. Volatility and range features can still narrow the issuer, and the plan states that limit.

One decision in each episode carries a planted alteration (a removed RSI reading, or five points added to the trend spread), cycled through all four positions and both kinds. The target scored is still the committee's forecast error against the market, and a clean-only contrast drops the altered decision.

### Experiment 1, second-model arm (registered December 8, 2026; corrected revision in commit after `ec35c66`)

The same cohort, prompts and analysis on `gpt-6-luna`, the model Experiment 2's refusal gate pinned, with a refusal rule from the start (a refused request is a missing vote, final; the seventh refusal stops the arm) and a recall gate of 48 requests before the first vote. The primary arm on `gpt-5.4-mini` stays the primary arm whatever either arm shows.

| | |
|---|---|
| Plan | [`report/human_free_study_v2_second_model/analysis_plan.md`](report/human_free_study_v2_second_model/analysis_plan.md), which states only what differs from the primary plan beside it |
| Manifest digest | `7765aad8ec1293e7a362fdabbfbf5da5e8264df140fa51cdf703f856318b682e` (revision r2) |
| Commitment digest | `5d041300cd7dc56443ef3120aa1bb4b2fc656cec2a3926cfb5d60136f399508e` (see [`COMMITMENT_second_model.md`](COMMITMENT_second_model.md)) |
| Outside timestamp | RFC 3161, DigiCert, 2026-12-08T07:51:58Z, on the digest list (`rfc3161/FREEZE_DIGESTS_v2_second_model_r2.tsr`) |
| Correction | Before any request, a reviewing agent session's go vote found that the first freeze (`3aefa0f4…`, commit `1b01871`, timestamp 02:00:03Z) could undercount the spend of retried requests. This revision fixes that, adds the reviewer's test, and records the superseded freeze in its manifest and digest list. The arm has sent no request. |

## Experiment 2: planted evidence faults (registered December 8, 2026, commit `afa08be`; results in `report/planted_fault_study_results/`)

Experiment 1's label is one noisy price path. This experiment asks a question with a checkable answer: when one decision's evidence carries a fault assigned at random, does the committee's stated confidence send the reviewer there more often than a random choice among the four, and if not, which other way of asking the same model does, at what cost on clean cases?

| | |
|---|---|
| Plan | [`report/planted_fault_study/analysis_plan.md`](report/planted_fault_study/analysis_plan.md) |
| Cohort | Experiment 1's 120 episodes; 480 clean packets and 960 designated versions under eight conditions (a placebo, a true gap, a missing copy, copy conflicts of 0.25, 1 and 3 within-instrument standard deviations, and two consistent shifts) |
| Answer key | a three-line script that finds every planted fault; no price outcome enters |
| Model | `gpt-6-luna`, the served model string and reasoning effort pinned by a registered refusal gate on synthetic packets before any cohort packet is sent; the plan states why this model and not Experiment 1's |
| Requests | 21,720 over eight stages: votes, instructed votes, open and informed follow-up questions, a second round, and three monitors |
| Decision rule | a t interval over 120 episode means for stated confidence, with chance at 0.25 and a fixed reading table; an exact episode-swap test, per-condition exact tests and Holm over five secondaries support it |
| Manifest digest | `ed0938c13ee5e38355a41c1ec815c17bc0b7f8a33584571c04c82b8e542ee637` |
| Outside timestamp | RFC 3161, DigiCert, 2026-12-08T01:38:03Z, on `manifest.json`, in [`rfc3161/`](rfc3161/) |

The design file, which names each episode's instrument and holds the cohort's readings, is withheld until the results and pinned by its digest. Its assignment of conditions to cases is a public function of the seed and of Experiment 1's public prompt register. Before this freeze, five AI reviewer sessions attacked the finished code with offline experiments and confirmed 91 defects, every one fixed and rechecked, as the plan's [`CHANGELOG.md`](report/planted_fault_study/CHANGELOG.md) records. Experiment 1 is not scored until this plan is public, and the manifest records Experiment 1's state at this freeze.

## History

- **April 2026.** A class assignment (Carnegie Mellon, 94-815 Agentic Technologies): LLM strategy agents read the same market data, disagree, and an evaluator explains the disagreement.
- **June 2026.** The assignment grew into a 120-episode benchmark with a report stating that agent confidence was no better than chance at selecting decisions for human review.
- **December 5, 2026.** The author withdrew that study. Its replay exposed a prior four-session outcome in 360 of 480 decision inputs, and 348 of its 480 decisions were dated on or before the documented knowledge cutoff of the model its release names, with ticker and date shown. Its repository is archived privately. No result of that study is used as evidence here. The frozen files quote its numbers to say what was withdrawn and why. The plan also takes two planning inputs from its run: the vote distributions in the power simulation (section 7) and the average output length in the cost estimate (section 10).
- **December 7, 2026.** This redesign: decisions after the cutoff, no identifiers and no prior outcome in any input, randomized balanced alterations, trivial comparators reported beside the model, and the plan public before the first response.
- **December 8, 2026 (UTC).** Experiment 2 registered, with its model's refusal gate, smoke gate and run to follow under its own rules.

The dates and the course are the author's account. The frozen plan does not record them.

## What "registered" means here

- The experiment's folder is frozen. `manifest.json` lists a SHA-256 for every other file in it, `manifest.sha256` seals the manifest, and the manifest digest above identifies it. `FREEZE_DIGESTS_v2.sha256` lists every frozen file, public or private, and the commitment digest is the SHA-256 of that list.
- This commit is the public record. A git timestamp is set by the committer, so the outside evidence of time is an RFC 3161 timestamp on the commitment digest, issued by DigiCert at 2026-12-07T08:39:23Z and stored in [`rfc3161/`](rfc3161/). The collector writes this commit's address into the first entry of its hash-chained attempts log, and the provider's own records date the first request.
- Files under `outputs/` (the cohort's `protocol.json`, the case roster, the price bars, the acquisition and review records, and later the logs) are private and appear here as hashes. The price bars (Alpaca SIP daily bars) stay private, and a replicator can download them again. A fresh download may differ in bytes, so a replication is accepted when the per-case labels match (plan section 14). Per-case labels are published with the results. The `reviewer/` and `pre_vote_review/` entries in the digest list are the unused human-review packets of the parent protocol and the records of the pre-vote review. No human review response was collected.
- Collection rules: every response must come from the pinned model snapshot or the run aborts. The first valid response to a request is final. Every attempt is logged. A vote that cannot be obtained after five response-level failures, or five transport-level failures, is recorded as missing and never given a default. Nothing is scored before the collection seal.

## Verify offline

With Python 3.11 or later, the dependencies pinned in `pyproject.toml` and its `dev` extra installed:

```sh
PYTHONPATH=. python -B -m pytest -q -p no:cacheprovider report/human_free_study report/human_free_study_v2 tests
shasum -a 256 FREEZE_DIGESTS_v2.sha256
grep -v "  outputs/" FREEZE_DIGESTS_v2.sha256 | grep -v -e "human_free_study/research_brief.md" -e "human_free_study/README.md" | shasum -a 256 -c -
openssl ts -verify -data FREEZE_DIGESTS_v2.sha256 -in rfc3161/FREEZE_DIGESTS_v2.tsr -CAfile "$(python -m certifi)"
```

The second command prints the commitment digest. The third checks the 53 public frozen files. The fourth checks the timestamp against a root certificate bundle (any bundle holding DigiCert Trusted Root G4 works). The commands in revision 2's README assume the author's environment and the private cohort, so use the ones above. The tests in `report/human_free_study_v2/` unset provider keys and block every socket. Tests that need the private cohort folder are skipped where it is absent (179 pass and 8 are skipped in this tree). The skipped ones include the point-in-time and no-identifier checks on the real cohort.

Experiment 1's second-model arm, in its own call (its modules share names with the primary arm's):

```sh
PYTHONPATH=. python -B -m pytest -q -p no:cacheprovider report/human_free_study_v2_second_model
shasum -a 256 FREEZE_DIGESTS_v2_second_model.sha256
grep -v "  outputs/" FREEZE_DIGESTS_v2_second_model.sha256 | shasum -a 256 -c -
openssl ts -verify -data FREEZE_DIGESTS_v2_second_model.sha256 -in rfc3161/FREEZE_DIGESTS_v2_second_model_r2.tsr -CAfile "$(python -m certifi)"
```

The second command prints the commitment digest above, the third checks the 25 public frozen files of the arm, and the fourth checks the timestamp. Tests that need the private cohort are skipped where it is absent (164 pass and 8 are skipped in this tree).

Experiment 2, in its own call:

```sh
PYTHONPATH=. python -B -m pytest -q -p no:cacheprovider report/planted_fault_study
PYTHONPATH=. python -B report/planted_fault_study/freeze.py --verify
shasum -a 256 report/planted_fault_study/manifest.json
openssl ts -verify -data report/planted_fault_study/manifest.json -in rfc3161/planted_fault_study_manifest.tsr -CAfile "$(python -m certifi)"
```

The first checks the code offline, skipping with a stated reason every check that needs the withheld design file or the private cohort. The second rebuilds every digest in the manifest. The third prints the manifest digest above. The fourth checks the timestamp.

## Limits stated in advance

In each experiment one pinned model plays all three roles. Experiment 1's outcome label is one realized price path, and Experiment 2's faults are a controlled instrument that says nothing about how often real feeds fail. Nothing here measures human reviewers, and nothing here is a training result. A null or negative result receives the same reporting as a positive one.

## Reading the frozen files

Frozen files are never edited, so some of their wording is out of date. This section says where.

- **Revision 1.** `report/human_free_study/` is the first revision of this plan. Revision 2 superseded it before any vote, and its plan still calls itself the active protocol. Two of its prose files are withheld from this tree: `research_brief.md`, a cover note, and the folder `README.md` that points to it. They are withheld because they were written for a private reader. Neither is part of the registered plan, and both are listed by hash in revision 1's manifest and in the digest list, so a later release can be checked. Revision 2's README says revision 1 stays "byte for byte"; that holds for the author's working repository and, here, for every file except those two.
- **Parent protocol.** The parent protocol (`73f2c674…`) is the cohort's private `protocol.json`: the roster, the price hashes and the hashes of the 20 method files. `report/prospective_protocol.md` is its prose description, written when the endpoint was human review. Revision 1 replaced that endpoint. Revision 2 keeps the cohort, prices, roles and model, and replaces revision 1's analysis. The "Delphi review" the description mentions was carried out by AI agents. In that description "v1" means the withdrawn study, never revision 1 of this plan. Its first section lists further defects of that study, and the commit it cites is in the private archive.
- **Pinned source files.** The parent protocol's digest covers 20 method files: `pyproject.toml`, `report/prospective_protocol.md` and 18 files under `src/`. Revision 2's manifest pins the two `__init__.py` files. All are published unchanged. Some carry text and code paths from the withdrawn study. Experiment 1 computes its uncertainty score with `model_signal_score` in `src/benchmark/oversight_allocation.py`, the same function the withdrawn study used, unchanged. Only that file's statements about the earlier study, including the word "pre-registered", are withdrawn with it, as is the thesis text in `src/benchmark/spec.py`. The scorer also imports helpers from `prospective_review.py` and `prospective_scoring.py`, whose docstrings describe human review, and the docstring of `src/benchmark/prospective.py` still describes a human-review experiment. `src/strategy_agents.py` holds an older prompt builder that shows a ticker. `src/market_data.py` holds an older download path. `pyproject.toml` names a script whose module is not in this tree. Experiment 1 builds its prompts in `src/benchmark/prospective_committee.py`, checks all 1,440 against `report/human_free_study_v2/prompt_register.csv`, and sends them through the pinned `src/llm.py` with the logged client installed in place of its default client. The plan's "correction branch" is a branch of the author's private working repository.
- **Agents and reviewers.** The plan's launch gate (section 10) is a go vote from each of two AI agent sessions, named `codex` and `fable` in the collector, recorded against the manifest digest in a private folder. The author set that condition. Where the revision 2 plan and its README speak of reviewers, and where section 12 says "people and sessions", they mean AI agent sessions and the author. In section 1, "no model call" means no request to the study model. In the parent protocol and in revision 1, "reviewers" are the human panel that was never convened.
- **Earlier freezes.** Revision 2 was frozen three times, each with zero votes, and only the last is published. `7dac6bb1…` recorded a transport cap of 20 in `manifest.json` where the plan and the code say 5. The manifest's `corrects` field records that error and the superseded digest. A second agent's independent check found it. `715acfe3…` was set aside while the text was still being written. The reasons for both are in private files listed by hash under `superseded/`. `ccfdae08…` is the registered freeze.
- **A stale test name.** One test name and one comment in `report/human_free_study_v2/test_v2_collect.py` still say twenty for that cap. The registered value is five (plan section 10, `logged_client.TRANSPORT_CAP`, `manifest.json`).

## Authorship

Pablo Zavala directs the study and decides every model call, registration and publication. AI coding agents (OpenAI Codex and Anthropic Claude Code sessions) wrote most of the code, tests and protocol text under his direction and reviewed each other's work. The revision 2 README records which session wrote which revision.
