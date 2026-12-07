# Human-free oversight study, revision 2

The active [research question and analysis plan](analysis_plan.md) measure how many wrong forecasts a committee's uncertainty score identifies with one flag per four decisions, against chance and against the trivial rules a reader would ask about. Revision 2 replaces revision 1 (`report/human_free_study/`) before any committee vote. Revision 1 stays in the repository byte for byte as the superseded record. Its integrity check now refuses to run against the cohort, because the cohort's `ACTIVE_STUDY.json` names revision 2.

Zero votes existed at this freeze. The freeze grants no permission to call the model.

## Files

| File | Role |
| --- | --- |
| `analysis_plan.md` | The dated revision: estimands, comparators, decision rule, collection rules, disclosures. |
| `score_v2.py` | The scorer. It accepts no option that changes the analysis. |
| `inference.py` | CR1 t interval over start dates, exact randomization p-value, bootstrap sensitivities. |
| `integrity_v2.py` | Verifies the freeze, the parent protocol, the prices, the collection seal, the attempts log and every vote. |
| `collect_logged.py` | Collects through the logged client and seals. The only file that can reach the provider. |
| `logged_client.py`, `attempt_log.py` | The replacement client and the hash-chained attempts log. |
| `prompt_register.py`, `prompt_register.csv` | Offline rebuild of all 1,440 prompts and their registered SHA-256 values. |
| `conftest.py`, `test_v2_*.py` | Offline tests. They unset provider keys and block every socket. |
| `manifest.json`, `manifest.sha256` | The freeze record: one SHA-256 per file above, and the seal over the record. |

The folder must hold exactly these files. An extra file or directory, including `__pycache__`, makes the integrity check refuse. Run Python with `-B`.

## Reproduce the offline checks

From the repository root, with the project environment:

```sh
PYTHONPATH=. ./.venv/bin/python -B -m pytest -q -p no:cacheprovider report/human_free_study_v2
PYTHONPATH=. ./.venv/bin/python -B report/human_free_study_v2/integrity_v2.py
```

The tests build their own synthetic cohorts. The logged client is exercised against the real OpenAI SDK with every HTTP exchange answered in-process. The tests in `test_v2_cohort_point_in_time.py` and the installed-freeze test read the private cohort folder and are skipped where it is absent. They read prices and prompts and never an outcome label.

## Collection, only under Pablo's authorization and with both go votes on file

```sh
PYTHONPATH=. ./.venv/bin/python -B -X pycache_prefix="$(mktemp -d)" \
  report/human_free_study_v2/collect_logged.py --approval "<Pablo's words, with the date>" \
  --public-commitment "<address of the public commit that carries this freeze>" \
  --env-file <file holding the dedicated project's key> --expect-project <project id>
```

The collector verifies the freeze, requires a go vote from each of the two agents for this manifest digest (`private/coordination/vote_codex.json` and `vote_fable.json` in the cohort folder), rebuilds the prompts and compares them with the register, writes the approval and both votes into the attempts log, installs the logged client, requests every vote that has no checkpoint, and seals. It prints `sealed`, `paused` (repeated transport failures, run the same command to resume) or `aborted` with the reason. After an abort it starts again only with `--clear-abort "<written reason>"`, or with `--release-holds "<evidence>" --provider-spend <USD>` when holds on requests with unknown billing reached the authorized amount. `--declare-cannot-finish "<reason>"` seals a run that cannot be completed. Section 10 of the plan defines every rule it applies. Keep the key file outside the repository. No account detail is written to any file in this folder.

## Scoring, only after the seal exists

```sh
PYTHONPATH=. ./.venv/bin/python -B -X pycache_prefix="$(mktemp -d)" report/human_free_study_v2/score_v2.py --write
```

Scoring also waits until the separate planted-fault study that reuses these 120 episodes is frozen and public, because this study's table of altered-case selection previews that study's primary endpoint on two fault types.

The scorer verifies the freeze, the seal, the log chain and every vote against its logged provider response, replays each episode from checkpoints and frozen prices, recomputes majorities and outcome labels independently, and prints JSON with every prespecified quantity. `--write` also saves the output beside the cohort, and the first write wins. Without the seal it stops with "Awaiting the committee votes and the collection seal."

## Freeze, timestamp and wording

`manifest.json` pins every file here, the parent protocol digest `73f2c674…`, the pinned model snapshot and the two package marker files the imports touch. The cohort's `ACTIVE_STUDY.json` pins the manifest. The earlier pointer is kept beside it under `superseded/`.

This is a local freeze. A hash stamp from an outside service makes it "timestamped". "Preregistered" is used only once a public registry entry or public release carries the plan, the scorer, the integrity module, this README and the digest list before the first vote. The price bars stay private and are published as hashes.

## Provenance

Revision 1 was written by a Codex Desktop thread on December 7, 2026. A four-lens pre-vote review with independent refutation followed. Revision 2 was written by a Claude Code session that took over the study files while that thread was idle. AI assistance contributed to the code, the tests and the protocol review. Pablo Zavala directs the study and decides every model call, registration and publication.
