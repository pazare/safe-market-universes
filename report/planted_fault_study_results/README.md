# Experiment 2 results: planted evidence faults

Written by the frozen scorer from the sealed collection of manifest `ed0938c13ee5e38355a41c1ec815c17bc0b7f8a33584571c04c82b8e542ee637`. Nothing in `report/planted_fault_study/` was edited.

**Primary reading (plan section 6):** stated confidence was no better than chance at the registered resolution of ten points, and did not locate the faulted decision: mean hit 0.239 against chance 0.250, 95% t interval [0.202, 0.275], 3 of 480 cells imputed. All five key secondaries rejected under Holm at family 0.05, among them an open follow-up question at 0.991 against 1/4. No placebo gate tripped. `results.md` gives every table.

**Collection:** 21,703 of 21,720 responses valid; 4 provider refusals, 1 request not sent because its bytes equalled a refused one, 12 blocked by a missing stage 1 response. Two stops, each cleared in writing and recorded in the seal: an HTTP 400 with code `invalid_response` on one request, which was asked again and answered, and a full local disk. The disk record carries a local file path; the sealed files are published unchanged so that their digests verify. Metered spend 6.56 USD.

**Files:** `results.md`, `results.json`, `seal.json` (with `seal.sha256`), `refusal_gate.json` and `smoke_report.json` (each with its digest), and `RESULT_FILES.sha256`.

**Withheld for now, as the plan's access rule requires:** the design file, the 1,440 packet versions, the attempt log and the individual responses. The plan forbids joining this experiment's responses to price outcomes before every arm of Experiment 1 on the same model is scored or sealed, and Experiment 1's `gpt-6-luna` arm has not run. They are published, with their digests checkable against the seal, once that holds; the scorer then reruns from them alone.
