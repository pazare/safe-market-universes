# Commitment: human-free oversight study, revision 2

**Commitment digest (SHA-256 of `FREEZE_DIGESTS_v2.sha256`):** `d2efe3122d982f2300f0e2c62077c0e1a112374183cee9e4e2f883439c75b480`

Frozen 2026-12-07T08:31:43+00:00 with zero of 1,440 planned committee votes collected. No committee vote,
score or result existed when this package was assembled.

## What this package holds

- `report/human_free_study_v2/`: the complete frozen revision. `analysis_plan.md` is the plan. `score_v2.py` and
  `inference.py` are the analysis. `integrity_v2.py` verifies the freeze and the sealed collection.
  `collect_logged.py`, `logged_client.py` and `attempt_log.py` are the only path to the model that the seal
  accepts. The pinned `src/llm.py` can still build its default client, and the seal refuses any vote that has no
  logged response.
  `manifest.json` (SHA-256 `ccfdae08015757abc37304b47d7f85790bfde4d6386859996c803f4ad90af87e`) pins every other file in the folder, and `manifest.sha256` seals it.
- `FREEZE_DIGESTS_v2.sha256`: 176 lines, one SHA-256 per frozen file: this revision, the superseded
  revision 1, the 20 pinned method files of the parent protocol, two package marker files and five test files,
  the cohort protocol and roster, the 12 price files, the acquisition and review records, the records of the two
  superseded freezes, and one manifest over the private provenance folder. The price bars and the other private
  files are represented by their hashes only.

## Statements

- One real cohort protocol for this model exists on the study machine: the 120-episode cohort of parent protocol
  `73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd`, with zero vote files. Scratch copies of that same protocol, made
  during the pre-vote review and the dress rehearsals, hold synthetic votes that were generated without any
  model. Every other protocol on the machine is a synthetic test fixture.
- Revision 1 of this plan (manifest `4ece3afd2c39e47123ef2a88946ae686cc615ac1eaefae80f59f1635c672eb65`) was superseded before any vote.
- Commit holding these bytes in the author's private working repository: `0a2676cbc8f43c119500b8b6fbb53e2317ee72f5`
  on branch `freeze/human-free-v2`. This public repository starts a new history from the same bytes, less the
  private `outputs/` folder and two revision 1 prose files that are listed by hash (see `README.md`).
- An RFC 3161 timestamp on the commitment digest (DigiCert, 2026-12-07T08:39:23Z, receipt in `rfc3161/`) shows
  these bytes existed at that time. This package becomes a preregistration only when it is posted to a public
  registry or public repository before the first vote.

## Verify

```sh
shasum -a 256 FREEZE_DIGESTS_v2.sha256          # equals the commitment digest above
shasum -a 256 report/human_free_study_v2/manifest.json  # equals the manifest digest above
```

With the full repository and the private cohort, `shasum -a 256 -c FREEZE_DIGESTS_v2.sha256` from the
repository root checks every frozen file. In the public tree, use the filtered check in `README.md`.
