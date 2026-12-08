# Commitment: human-free oversight study, revision 2, second-model arm

**Commitment digest (SHA-256 of `FREEZE_DIGESTS_v2_second_model.sha256`):** `5d041300cd7dc56443ef3120aa1bb4b2fc656cec2a3926cfb5d60136f399508e`

Frozen 2026-12-08T07:45:52+00:00 with zero of this arm's 1,440 planned committee votes collected and its recall
gate not yet run. No vote, score or result of this arm existed when this package was assembled.

## What this package holds

- `human_free_study_v2_second_model/`: the complete frozen arm. `analysis_plan.md` states what differs from the primary plan, which
  sits beside it byte for byte as `primary_analysis_plan.md`. `manifest.json` (SHA-256
  `7765aad8ec1293e7a362fdabbfbf5da5e8264df140fa51cdf703f856318b682e`) pins every file in the folder.
- `FREEZE_DIGESTS_v2_second_model.sha256`: 51 lines, one SHA-256 per frozen file: this arm's folder, its protocol, its pointer and
  the 12 price files. The price bars and the roster are represented by their hashes only.

## Statements

- The primary arm is manifest `ccfdae08015757abc37304b47d7f85790bfde4d6386859996c803f4ad90af87e`, public at https://github.com/pazare/safe-market-universes/commit/b3a37545e39971690ecc31adb5e87ee3d720087e,
  model `gpt-5.4-mini`. It stays the primary arm whatever either arm shows.
- This arm's protocol (`dbb7a0977948d734685ab3c708141d762505e93cc8226eebead8ea3265aa8d9c`) is the primary protocol
  (`73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd`) with the single field `model` changed to `gpt-6-luna`.
- Local commit holding these bytes: `3f85849a97e7820a153a293cf87352e2bcb75dfe` on branch `freeze/human-free-v2`.
- This package becomes a preregistration only when it is posted to a public repository before the arm's first request.

## Verify

```sh
shasum -a 256 FREEZE_DIGESTS_v2_second_model.sha256
shasum -a 256 human_free_study_v2_second_model/manifest.json
```
