# Commitment: human-free oversight study, revision 2, second-model arm

**Commitment digest (SHA-256 of `FREEZE_DIGESTS_v2_second_model.sha256`):** `3346532ddb87171e78c8d6719a456a407396305f8fbbf88c72e1a3813eccba16`

Frozen 2026-12-08T01:58:12+00:00 with zero of this arm's 1,440 planned committee votes collected and its recall
gate not yet run. No vote, score or result of this arm existed when this package was assembled.

## What this package holds

- `human_free_study_v2_second_model/`: the complete frozen arm. `analysis_plan.md` states what differs from the primary plan, which
  sits beside it byte for byte as `primary_analysis_plan.md`. `manifest.json` (SHA-256
  `3aefa0f40d06c8347d3f9b6029ad9087109508de549f0304fd46147fffc76fcd`) pins every file in the folder.
- `FREEZE_DIGESTS_v2_second_model.sha256`: 39 lines, one SHA-256 per frozen file: this arm's folder, its protocol, its pointer and
  the 12 price files. The price bars and the roster are represented by their hashes only.

## Statements

- The primary arm is manifest `ccfdae08015757abc37304b47d7f85790bfde4d6386859996c803f4ad90af87e`, public at https://github.com/pazare/safe-market-universes/commit/b3a37545e39971690ecc31adb5e87ee3d720087e,
  model `gpt-5.4-mini`. It stays the primary arm whatever either arm shows.
- This arm's protocol (`dbb7a0977948d734685ab3c708141d762505e93cc8226eebead8ea3265aa8d9c`) is the primary protocol
  (`73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd`) with the single field `model` changed to `gpt-6-luna`.
- Local commit holding these bytes: `73795179d85ab2607c592173734ad144c1e43d2d` on branch `freeze/human-free-v2`.
- This package becomes a preregistration only when it is posted to a public repository before the arm's first request.

## Verify

```sh
shasum -a 256 FREEZE_DIGESTS_v2_second_model.sha256
shasum -a 256 human_free_study_v2_second_model/manifest.json
```
