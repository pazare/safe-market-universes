# Human-free oversight study, revision 2: second-model arm

A replication of the [primary study](../human_free_study_v2/README.md) on the identical 480 cases and prompts with a second model, `gpt-6-luna`. [`analysis_plan.md`](analysis_plan.md) is this arm's dated revision. It states what differs from the primary plan, which is kept beside it byte for byte as `primary_analysis_plan.md`. `gpt-5.4-mini` remains the primary arm whatever either arm shows.

Zero votes of this arm existed at this freeze. The freeze grants no permission to call the model.

## Files

| File | Role |
| --- | --- |
| `analysis_plan.md` | This arm's revision: model, requests, collection changes, contamination controls, reporting rules. |
| `primary_analysis_plan.md` | The primary plan, unchanged. Everything this arm does not restate. |
| `score_v2.py`, `inference.py` | The primary arm's scorer and inference, plus the cutoff-margin sensitivity. |
| `integrity_v2.py` | Verifies the freeze, that the sibling protocol differs from the primary one in `model` only, the seal, the log and every vote. |
| `collect_logged.py` | Collects through the logged client and seals. The only file that can reach the provider for votes. |
| `logged_client.py`, `attempt_log.py` | The replacement client and the hash-chained attempts log, with the refusal rule and the reasoning-effort check. |
| `prompt_register.py`, `prompt_register.csv` | The primary arm's prompt register, byte for byte. |
| `recall_gate.py`, `recall_register.csv` | The recall gate that runs before the first vote, and the SHA-256 values of its 48 prompts. |
| `conftest.py`, `test_v2_*.py` | Offline tests. They unset provider keys and block every socket. |
| `manifest.json`, `manifest.sha256` | The freeze record. |

The folder must hold exactly these files. Run Python with `-B`.

## Reproduce the offline checks

```sh
PYTHONPATH=. ./.venv/bin/python -B -m pytest -q -p no:cacheprovider report/human_free_study_v2_second_model
PYTHONPATH=. ./.venv/bin/python -B report/human_free_study_v2_second_model/integrity_v2.py
```

The spend scenarios in the tests run with fixed scenario prices and bounds, set in `conftest.py`. The tests marked `registered_constants` check this arm's registered figures.

## Collection and scoring

As in the primary arm's README, from this folder, with four workers by default. Collection needs Pablo's separate approval for this arm, both go votes for this manifest, the address of the public commit that carries this freeze, and the sealed result of the recall gate. Scoring waits for the seal, and for the planted-fault study that reuses these episodes to be frozen and public.

## Provenance

Written by the Claude Code session that wrote revision 2 of the primary study. AI assistance contributed to the code, the tests and the review. Pablo Zavala directs the study and decides every model call, registration and publication.
