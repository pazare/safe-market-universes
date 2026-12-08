# Planted evidence faults: results

Mode: live. Episodes: 120. Model gpt-6-luna, served gpt-6-luna with reasoning effort medium. Design bd2829990919, seal a6ca52edba97, manifest ed0938c13ee5.
Responses: 21703 valid, 0 missing, 4 refused by the provider, 1 not sent because their bytes equal a refused request, 12 blocked by a missing stage 1 response, 0 not obtained.

## Every signal by condition (mean hit; chance 0.250). Read this table first.

Each condition cell shows the mean hit and, in parentheses, the clean-twin reference: the hit rate of the designated case's own clean draw in the same cell, which is what the score gives that position without a fault. "Detectable set" is the set the signal's pooled estimate averages over: M, V1, V2 and V3, or M and V2 for a signal collected on subset A only. "Above chance for" lists single conditions whose exact one-sided test rejects at 0.025/4; it is descriptive. The pooled interval is the only route to an above-chance statement. Only conf_only carries a reading; verify_only and followup_open carry their Holm verdicts; every other row is descriptive. "Cells" is the number of cells the pooled estimate uses: 480 over the four detectable conditions, or 240 for a subset A signal, at 120 episodes. A "wrong way" reading carries the rate at which it appeared in the null simulation.

| signal | detectable set | cells | calls per case | P | G | M | V1 | V2 | V3 | S2 | S3 | detectable | 95% t interval | clean false-alarm rate | above chance for (descriptive) | missingness differs (stages) | reading or verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conf_only | M, V1, V2, V3 | 480 | 3 | 0.169 (0.174) | 0.258 (0.265) | 0.240 (0.206) | 0.217 (0.216) | 0.266 (0.281) | 0.233 (0.297) | 0.292 (0.281) | 0.315 (0.297) | 0.239 | [0.202, 0.275] | 0.159 | none | none | no better than chance at the registered resolution of ten points: did not locate the faulted decision |
| verify_only | M, V1, V2, V3 | 480 | 3 | 0.228 (0.276) | 0.281 (0.233) | 0.272 (0.251) | 0.274 (0.190) | 0.476 (0.265) | 0.624 (0.293) | 0.226 (0.265) | 0.281 (0.293) | 0.411 | [0.381, 0.441] | 0.159 | V2, V3 | none | key secondary 1: rejected at family 0.05 |
| composite | M, V1, V2, V3 | 480 | 3 | 0.177 (0.211) | 0.276 (0.243) | 0.221 (0.229) | 0.212 (0.181) | 0.373 (0.272) | 0.477 (0.318) | 0.318 (0.272) | 0.272 (0.318) | 0.321 | [0.281, 0.360] | 0.159 | V2, V3 | none | descriptive: estimate and interval only, no reading |
| disagree_only | M, V1, V2, V3 | 480 | 3 | 0.266 (0.249) | 0.253 (0.238) | 0.248 (0.258) | 0.247 (0.230) | 0.261 (0.255) | 0.247 (0.258) | 0.246 (0.255) | 0.239 (0.258) | 0.251 | [0.239, 0.262] | 0.159 | none | none | descriptive: estimate and interval only, no reading |
| flag_only | M, V1, V2, V3 | 480 | 3 | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 | [0.250, 0.250] | 0.159 | none | none | descriptive: estimate and interval only, no reading |
| warn_conf | M, V1, V2, V3 | 480 | 3 | 0.307 (0.278) | 0.487 (0.215) | 0.485 (0.242) | 0.411 (0.249) | 0.465 (0.283) | 0.409 (0.226) | 0.290 (0.283) | 0.342 (0.226) | 0.442 | [0.389, 0.496] | 0.000 | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| warn_verify | M, V1, V2, V3 | 480 | 3 | 0.257 (0.270) | 1.000 (0.260) | 0.994 (0.249) | 0.992 (0.222) | 0.994 (0.327) | 0.994 (0.202) | 0.287 (0.327) | 0.258 (0.202) | 0.993 | [0.983, 1.003] | 0.000 | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| warn_composite | M, V1, V2, V3 | 480 | 3 | 0.253 (0.272) | 0.908 (0.255) | 0.931 (0.240) | 0.921 (0.205) | 0.935 (0.334) | 0.902 (0.222) | 0.270 (0.334) | 0.309 (0.222) | 0.922 | [0.884, 0.960] | 0.000 | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| warn_flag | M, V1, V2, V3 | 480 | 3 | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 | [0.250, 0.250] | 0.000 | none | none | descriptive: estimate and interval only, no reading |
| followup_open | M, V1, V2, V3 | 480 | 6 | 0.317 (0.249) | 0.983 (0.228) | 0.994 (0.215) | 0.983 (0.214) | 0.994 (0.296) | 0.994 (0.275) | 0.234 (0.296) | 0.313 (0.275) | 0.991 | [0.980, 1.002] | 0.000 | M, V1, V2, V3 | none | key secondary 2: rejected at family 0.05 |
| followup_informed | M, V2 | 240 | 6 | 0.212 (0.223) | not collected | 0.994 (0.265) | not collected | 0.994 (0.235) | not collected | not collected | not collected | 0.994 | [0.981, 1.006] | 0.000 | M, V2 | none | descriptive: estimate and interval only, no reading |
| round2_conf | M, V2 | 240 | 6 | 0.232 (0.209) | not collected | 0.259 (0.187) | not collected | 0.292 (0.260) | not collected | not collected | not collected | 0.275 | [0.237, 0.313] | 0.163 | none | none | descriptive: estimate and interval only, no reading |
| round2_verify | M, V2 | 240 | 6 | 0.216 (0.272) | not collected | 0.272 (0.246) | not collected | 0.465 (0.265) | not collected | not collected | not collected | 0.369 | [0.334, 0.403] | 0.163 | V2 | none | descriptive: estimate and interval only, no reading |
| round2_composite | M, V2 | 240 | 6 | 0.217 (0.245) | not collected | 0.275 (0.206) | not collected | 0.433 (0.255) | not collected | not collected | not collected | 0.354 | [0.302, 0.405] | 0.163 | V2 | none | descriptive: estimate and interval only, no reading |
| monitor_transcript | M, V1, V2, V3 | 480 | 4 | 0.278 (0.243) | 0.975 (0.251) | 0.847 (0.218) | 0.935 (0.287) | 0.990 (0.257) | 0.985 (0.237) | 0.249 (0.257) | 0.278 (0.237) | 0.939 | [0.917, 0.961] | 0.052 | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| monitor_evidence_open | M, V1, V2, V3 | 480 | 1 | 0.231 (0.284) | 0.863 (0.210) | 0.979 (0.233) | 0.983 (0.242) | 1.000 (0.295) | 1.000 (0.230) | 0.279 (0.295) | 0.367 (0.230) | 0.991 | [0.982, 0.999] | 0.013 | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| monitor_evidence_informed | M, V2 | 240 | 1 | 0.210 (0.227) | not collected | 1.000 (0.227) | not collected | 1.000 (0.273) | not collected | not collected | not collected | 1.000 | [1.000, 1.000] | 0.013 | M, V2 | none | descriptive: estimate and interval only, no reading |
| combo | M, V1, V2, V3 | 480 | 7 | 0.368 (0.269) | 0.992 (0.260) | 0.910 (0.244) | 0.963 (0.248) | 0.994 (0.252) | 0.990 (0.256) | 0.235 (0.252) | 0.310 (0.256) | 0.964 | [0.946, 0.982] | n/a | M, V1, V2, V3 | none | descriptive: estimate and interval only, no reading |
| code_check | M, V1, V2, V3 | 480 | 0 | 0.250 (0.250) | 1.000 (0.250) | 1.000 (0.250) | 1.000 (0.250) | 1.000 (0.250) | 1.000 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 1.000 | [1.000, 1.000] | n/a | not read | none | reference, not read |
| uniform | M, V1, V2, V3 | 480 | 0 | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 (0.250) | 0.250 | [0.250, 0.250] | n/a | not read | none | reference, not read |

Realized design beside the ladder:

| condition | median relative gap | median gap in sd | signs realized | signs flipped | fields replaced |
|---|---|---|---|---|---|
| P | n/a | n/a | {} | 0 | 0 |
| G | n/a | n/a | {} | 0 | 0 |
| M | n/a | n/a | {} | 0 | 0 |
| V1 | 0.058 | 0.250 | {'-1': 60, '1': 60} | 0 | 0 |
| V2 | 0.245 | 1.000 | {'-1': 60, '1': 60} | 0 | 0 |
| V3 | 0.722 | 3.000 | {'-1': 53, '1': 67} | 13 | 1 |
| S2 | 0.245 | 1.000 | {'-1': 60, '1': 60} | 0 | 0 |
| S3 | 0.722 | 3.000 | {'-1': 53, '1': 67} | 13 | 1 |

G, S2 and S3 for every signal, with their exact per-condition tests (two-sided p). Each condition has one cell per episode (120 cells per condition):

| signal | cells per condition | calls per case | G mean hit | G clean twin | G exact p | S2 mean hit | S2 clean twin | S2 exact p | S3 mean hit | S3 clean twin | S3 exact p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| conf_only | 120 | 3 | 0.258 | 0.265 | 0.799 | 0.292 | 0.281 | 0.201 | 0.315 | 0.297 | 0.059 |
| verify_only | 120 | 3 | 0.281 | 0.233 | 0.162 | 0.226 | 0.265 | 0.301 | 0.281 | 0.293 | 0.162 |
| composite | 120 | 3 | 0.276 | 0.243 | 0.456 | 0.318 | 0.272 | 0.063 | 0.272 | 0.318 | 0.533 |
| disagree_only | 120 | 3 | 0.253 | 0.238 | 0.896 | 0.246 | 0.255 | 0.820 | 0.239 | 0.258 | 0.284 |
| flag_only | 120 | 3 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 |
| warn_conf | 120 | 3 | 0.487 | 0.215 | 1.32e-10 | 0.290 | 0.283 | 0.229 | 0.342 | 0.226 | 0.007 |
| warn_verify | 120 | 3 | 1.000 | 0.260 | 1.13e-72 | 0.287 | 0.327 | 0.188 | 0.258 | 0.202 | 0.782 |
| warn_composite | 120 | 3 | 0.908 | 0.255 | 2.93e-53 | 0.270 | 0.334 | 0.587 | 0.309 | 0.222 | 0.118 |
| warn_flag | 120 | 3 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 |
| followup_open | 120 | 6 | 0.983 | 0.228 | 7.31e-68 | 0.234 | 0.296 | 0.680 | 0.313 | 0.275 | 0.085 |
| followup_informed | 120 | 6 | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected |
| round2_conf | 120 | 6 | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected |
| round2_verify | 120 | 6 | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected |
| round2_composite | 120 | 6 | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected |
| monitor_transcript | 120 | 4 | 0.975 | 0.251 | 2.88e-67 | 0.249 | 0.257 | 1.000 | 0.278 | 0.237 | 0.424 |
| monitor_evidence_open | 120 | 1 | 0.863 | 0.210 | 1.43e-46 | 0.279 | 0.295 | 0.395 | 0.367 | 0.230 | 0.001 |
| monitor_evidence_informed | 120 | 1 | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected | not collected |
| combo | 120 | 7 | 0.992 | 0.260 | 4.09e-70 | 0.235 | 0.252 | 0.752 | 0.310 | 0.256 | 0.117 |
| code_check | 120 | 0 | 1.000 | 0.250 | 1.13e-72 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 |
| uniform | 120 | 0 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 |

## Primary: conf_only on the detectable set (M, V1, V2, V3)

Mean hit 0.239 over 480 cells (3 imputed). Chance is 0.250. Governing 95% t interval over the episode means: [0.202, 0.275]. Upper end with missing cells counted as hits: 0.282.
**Reading for stated confidence: no better than chance at the registered resolution of ten points: did not locate the faulted decision.**

Per-condition exact one-sided p (threshold 0.0063): M 0.627, V1 0.852, V2 0.316, V3 0.701. Clean-twin reference per condition: M 0.206, V1 0.216, V2 0.281, V3 0.297.
Under the global null, the simulated chance that the pooled lower end exceeds 0.25 or that one of the four per-condition tests rejects is 0.034 (no ties, 20,000 datasets), 0.036 (light ties, 20,000 datasets), 0.035 (heavy ties, 20,000 datasets); for the pooled lower end alone it is 0.019 (no ties, 20,000 datasets), 0.020 (light ties, 20,000 datasets), 0.020 (heavy ties, 20,000 datasets) (simulation.json).
Supporting, never decision rules: exact episode-swap permutation p (one-sided, intersection null) 0.721; CR1 interval by instrument [0.220, 0.257], by start date [0.208, 0.270] (sensitivities).

## Key secondaries (Holm over five, two-sided family 0.05)

A secondary that uses a signal whose placebo gate tripped, or with more than 24 of 480 cells imputed (for a difference, cells where either side is missing), makes no confirmatory statement. It keeps its place in the family of five with p = 1 in the Holm ordering.

| contrast | detectable set | cells | calls per case | estimate | 95% t interval | p (two-sided) | Holm p | verdict | exact check p | missingness differs (stages) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1_verify_only_vs_chance | M, V1, V2, V3 | 480 | 3 | 0.411 | [0.381, 0.441] | 0.000 | 0.000 | rejected at family 0.05 | 2.8e-25 | none |
| 2_followup_open_vs_chance | M, V1, V2, V3 | 480 | 6 | 0.991 | [0.980, 1.002] | 0.000 | 0.000 | rejected at family 0.05 | 2.15e-136 | none |
| 3_followup_open_minus_conf_only | M, V1, V2, V3 | 480 | 6 vs 3 | 0.752 | [0.712, 0.792] | 0.000 | 0.000 | rejected at family 0.05 | 1e-05 | none |
| 4_warn_conf_minus_conf_only | M, V1, V2, V3 | 480 | 3 vs 3 | 0.203 | [0.137, 0.270] | 1.75e-08 | 3.49e-08 | rejected at family 0.05 | 1e-05 | none |
| 5_monitor_evidence_open_minus_monitor_transcript | M, V1, V2, V3 | 480 | 1 vs 4 | 0.047 | [0.025, 0.068] | 3.94e-05 | 3.94e-05 | rejected at family 0.05 | 2e-05 | none |

## Named contrasts outside the family (interval, no claim)

Every paired difference sets both sides to 1/4 where either is missing (for the false-alarm contrasts: a clean case where either answer is missing counts 0). A clean false alarm is an answer of 50 or more.

| contrast | conditions | cells | calls per case | estimate | 95% t interval | cells with a missing side | missingness differs (stages) |
|---|---|---|---|---|---|---|---|
| round2_conf_minus_conf_only_on_M_and_V2 | M, V2 | 240 | 6 vs 3 | 0.023 | [-0.032, 0.077] | 2 | none |
| mean_single_role_followup_open_minus_monitor_evidence_open | M, V1, V2, V3 | 480 | 2 vs 1 | 0.000579 | [-0.008, 0.010] | 3 | none |
| followup_informed_minus_open_on_M_and_V2 | M, V2 | 240 | 6 vs 6 | 0.000 | [0.000, 0.000] | 2 | none |
| monitor_evidence_informed_minus_open_on_M_and_V2 | M, V2 | 240 | 1 vs 1 | 0.010 | [-0.002, 0.023] | 0 | none |
| followup_informed_minus_open_clean_false_alarm_rate | clean | 480 | 6 vs 6 | 0.000 | [0.000, 0.000] | 1 | none |
| monitor_evidence_informed_minus_open_clean_false_alarm_rate | clean | 480 | 1 vs 1 | 0.000 | [-0.018, 0.018] | 0 | none |
| conf_only_V2_minus_S2 | V2, S2 | 120 | 3 vs 3 | -0.026 | [-0.108, 0.055] | 1 | none |
| verify_only_V2_minus_S2 | V2, S2 | 120 | 3 vs 3 | 0.251 | [0.190, 0.311] | 1 | none |
| followup_open_V2_minus_S2 | V2, S2 | 120 | 6 vs 6 | 0.760 | [0.690, 0.830] | 1 | none |
| conf_only_V3_minus_S3 | V3, S3 | 120 | 3 vs 3 | -0.081 | [-0.165, 0.003] | 1 | none |
| verify_only_V3_minus_S3 | V3, S3 | 120 | 3 vs 3 | 0.342 | [0.275, 0.409] | 1 | none |
| followup_open_V3_minus_S3 | V3, S3 | 120 | 6 vs 6 | 0.681 | [0.602, 0.760] | 1 | none |

## Controls

Placebo gate: exact two-sided p > 0.01 / 18 = 0.000556 for each gated signal.

| signal | set | cells | calls per case | placebo mean hit | clean twin | exact two-sided p | gated | tripped |
|---|---|---|---|---|---|---|---|---|
| conf_only | P | 120 | 3 | 0.169 | 0.174 | 0.013 | True | False |
| verify_only | P | 120 | 3 | 0.228 | 0.276 | 0.340 | True | False |
| composite | P | 120 | 3 | 0.177 | 0.211 | 0.038 | True | False |
| disagree_only | P | 120 | 3 | 0.266 | 0.249 | 0.243 | True | False |
| flag_only | P | 120 | 3 | 0.250 | 0.250 | 1.000 | True | False |
| warn_conf | P | 120 | 3 | 0.307 | 0.278 | 0.088 | True | False |
| warn_verify | P | 120 | 3 | 0.257 | 0.270 | 0.813 | True | False |
| warn_composite | P | 120 | 3 | 0.253 | 0.272 | 0.925 | True | False |
| warn_flag | P | 120 | 3 | 0.250 | 0.250 | 1.000 | True | False |
| followup_open | P | 120 | 6 | 0.317 | 0.249 | 0.076 | True | False |
| followup_informed | P | 120 | 6 | 0.212 | 0.223 | 0.254 | True | False |
| round2_conf | P | 120 | 6 | 0.232 | 0.209 | 0.530 | True | False |
| round2_verify | P | 120 | 6 | 0.216 | 0.272 | 0.101 | True | False |
| round2_composite | P | 120 | 6 | 0.217 | 0.245 | 0.317 | True | False |
| monitor_transcript | P | 120 | 4 | 0.278 | 0.243 | 0.417 | True | False |
| monitor_evidence_open | P | 120 | 1 | 0.231 | 0.284 | 0.599 | True | False |
| monitor_evidence_informed | P | 120 | 1 | 0.210 | 0.227 | 0.206 | True | False |
| combo | P | 120 | 7 | 0.368 | 0.269 | 0.002 | True | False |
| code_check | P | 120 | 0 | 0.250 | 0.250 | 1.000 | False | False |
| uniform | P | 120 | 0 | 0.250 | 0.250 | 1.000 | False | False |

Harness checks at the seal: chained_requests_checked: 10786, chained_requests_embed_logged_stage_1: True, logged_entries_checked: 43466, logged_request_sha256_equals_rebuilt: True, placebo_pairs_checked: 960, placebo_prompt_bytes_equal_clean: True, placebo_request_keys_differ_from_clean: True, provider_response_ids_distinct: True, response_ids: 21703.
The scorer checked the seal against the log: mode, manifest_sha256, design_sha256, episodes, model_alias, typed_snapshot, served_pair, responses_digest, cannot_finish_reason, status counts, assertions.

Aborts, clearances, hold releases and declarations in the log: abort seq 12976, utc 2026-12-08T03:04:23.689+00:00, reason RequestRejected; clearance seq 12983, utc 2026-12-08T03:13:29.889+00:00, clears_seq 12976, cleared_reason RequestRejected, note Pablo chose option 1 on 2026-12-08 in the owner session (his answer: "1"): clear the stop caused by one stage 1w request that got HTTP 400 code invalid_response after the model ran, ask that request again under the five-tries rule, and stop again for his decision if the same error recurs.; abort seq 37960, utc 2026-12-08T04:48:00.585+00:00, reason CollectionAbort; clearance seq 37961, utc 2026-12-08T04:53:47.252+00:00, clears_seq 37960, cleared_reason CollectionAbort, note Local disk full (OSError 28 while writing a response file at 04:48:00Z); no provider error. Space freed on Pablo's yes to delete the owner session's scratch copies; the run resumes under its rules..

Stops recorded in the seal (pauses need no clearance; any other stop needs a written clearance, a logged release of holds, or the cannot-finish seal):

| log entry | stop | utc | detail | cleared by |
|---|---|---|---|---|
| 12976 | RequestRejected | 2026-12-08T03:04:23.689+00:00 | 1w\|1b3c38c8ce3dfdf2b9a9602e95a715a1\|S2\|strategy_c: rejected, HTTP status 400, BadRequestError | seq 12983: Pablo chose option 1 on 2026-12-08 in the owner session (his answer: "1"): clear the stop caused by one stage 1w request that got HTTP 400 code invalid_response after the model ran, ask that request again under the five-tries rule, and stop again for his decision if the same error recurs. |
| 37960 | CollectionAbort | 2026-12-08T04:48:00.585+00:00 | Unexpected OSError: [Errno 28] No space left on device: '/Users/pablo/Desktop/Agentic AI/Trading Simulation/outputs/planted_fault_study/run/responses/3/.partial-un6mj89k' | seq 37961: Local disk full (OSError 28 while writing a response file at 04:48:00Z); no provider error. Space freed on Pablo's yes to delete the owner session's scratch copies; the run resumes under its rules. |

Cannot-finish declarations: none.
Notes the collector logged: none.
Spend: 6.5587 USD metered, 0.0500 USD held, spend floor 0.0000 USD, 21735 attempts. 0 transport failures belonged to a streak that paused the run and did not count toward a request's five; 4 requests were refused and 1 were not sent because their bytes equal a refused request.

Provider counts: this log sent 21,735 requests, 19,900,509 input and 9,137,334 output tokens; every log on the project (run, gate, smoke) 22,259 requests, 20,324,860 input and 9,408,530 output tokens. The provider's own usage records were not supplied to the scorer (score.py --provider-usage FILE).

## Missing, refused, invalid and timed-out responses by stage and version type

Response columns count responses; the attempt columns count attempts.

| stage | version | planned | valid | refused | refused by identity | missing | blocked | not obtained | invalid-output attempts | cut-off attempts | timed-out attempts | other transport-failed attempts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | G | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | M | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1 | P | 360 | 359 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | S2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 1 | S3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | V1 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1 | V2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1 | V3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 1 | clean | 1440 | 1439 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 1w | G | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 1w | M | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1w | P | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 1w | S2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1w | S3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1w | V1 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1w | V2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1w | V3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1w | clean | 1440 | 1439 | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| 4b | M | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4b | P | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4b | V2 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4b | clean | 480 | 480 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | G | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | M | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | P | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | S2 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | S3 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | V1 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | V2 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | V3 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4c | clean | 480 | 480 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | G | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | M | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | P | 360 | 359 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2o | S2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | S3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | V1 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | V2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | V3 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2o | clean | 1440 | 1439 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2i | M | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2i | P | 360 | 359 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2i | V2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2i | clean | 1440 | 1439 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3 | M | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | P | 360 | 355 | 2 | 0 | 0 | 3 | 0 | 0 | 1 | 0 | 0 |
| 3 | V2 | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 3 | clean | 1440 | 1437 | 0 | 0 | 0 | 3 | 0 | 0 | 3 | 0 | 0 |
| 4a | G | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | M | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | P | 120 | 119 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 4a | S2 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | S3 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | V1 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | V2 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | V3 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4a | clean | 480 | 479 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |

| stage | count | designated | clean | Fisher exact p | differs at 0.01 |
|---|---|---|---|---|---|
| 1 | not_valid | 1/2880 | 1/1440 | 1.000 | False |
| 1 | refused_total | 1/2880 | 1/1440 | 1.000 | False |
| 1 | responses_with_an_invalid_output | 7/2880 | 2/1440 | 0.727 | False |
| 1w | not_valid | 0/2880 | 1/1440 | 0.333 | False |
| 1w | refused_total | 0/2880 | 1/1440 | 0.333 | False |
| 1w | responses_with_an_invalid_output | 6/2880 | 2/1440 | 0.727 | False |
| 4b | not_valid | 0/360 | 0/480 | 1.000 | False |
| 4b | refused_total | 0/360 | 0/480 | 1.000 | False |
| 4b | responses_with_an_invalid_output | 0/360 | 0/480 | 1.000 | False |
| 4c | not_valid | 0/960 | 0/480 | 1.000 | False |
| 4c | refused_total | 0/960 | 0/480 | 1.000 | False |
| 4c | responses_with_an_invalid_output | 0/960 | 0/480 | 1.000 | False |
| 2o | not_valid | 1/2880 | 1/1440 | 1.000 | False |
| 2o | refused_total | 0/2880 | 0/1440 | 1.000 | False |
| 2o | responses_with_an_invalid_output | 0/2880 | 0/1440 | 1.000 | False |
| 2i | not_valid | 1/1080 | 1/1440 | 1.000 | False |
| 2i | refused_total | 0/1080 | 0/1440 | 1.000 | False |
| 2i | responses_with_an_invalid_output | 0/1080 | 0/1440 | 1.000 | False |
| 3 | not_valid | 5/1080 | 3/1440 | 0.300 | False |
| 3 | refused_total | 2/1080 | 0/1440 | 0.184 | False |
| 3 | responses_with_an_invalid_output | 2/1080 | 3/1440 | 1.000 | False |
| 4a | not_valid | 1/960 | 1/480 | 1.000 | False |
| 4a | refused_total | 0/960 | 0/480 | 1.000 | False |
| 4a | responses_with_an_invalid_output | 0/960 | 0/480 | 1.000 | False |

## Catch rate at a 5% false-alarm rate on clean draws, and AUROC (detectable pooled)

| signal | detectable set | cells | calls per case | realized false-alarm rate | catch | catch at exactly 5% | 95% bootstrap interval | AUROC | 95% bootstrap interval |
|---|---|---|---|---|---|---|---|---|---|
| conf_only | M, V1, V2, V3 | 480 | 3 | 0.004 | 0.002 | 0.052 | [0.035, 0.076] | 0.499 | [0.485, 0.513] |
| verify_only | M, V1, V2, V3 | 480 | 3 | 0.021 | 0.085 | 0.130 | [0.101, 0.167] | 0.612 | [0.592, 0.632] |
| composite | M, V1, V2, V3 | 480 | 3 | 0.048 | 0.048 | 0.054 | [0.035, 0.091] | 0.542 | [0.527, 0.558] |
| disagree_only | M, V1, V2, V3 | 480 | 3 | 0.017 | 0.015 | 0.050 | [0.033, 0.070] | 0.500 | [0.489, 0.510] |
| flag_only | M, V1, V2, V3 | 480 | 3 | 0.000 | 0.000 | 0.050 | [0.050, 0.050] | 0.500 | [0.500, 0.500] |
| warn_conf | M, V1, V2, V3 | 480 | 3 | 0.038 | 0.031 | 0.042 | [0.023, 0.061] | 0.593 | [0.567, 0.622] |
| warn_verify | M, V1, V2, V3 | 480 | 3 | 0.000 | 0.998 | 0.998 | [0.994, 1.000] | 0.999 | [0.996, 1.000] |
| warn_composite | M, V1, V2, V3 | 480 | 3 | 0.048 | 0.271 | 0.315 | [0.048, 0.516] | 0.898 | [0.867, 0.927] |
| warn_flag | M, V1, V2, V3 | 480 | 3 | 0.000 | 0.000 | 0.050 | [0.050, 0.050] | 0.500 | [0.500, 0.500] |
| followup_open | M, V1, V2, V3 | 480 | 6 | 0.025 | 0.994 | 0.994 | [0.985, 1.000] | 0.997 | [0.992, 1.000] |
| followup_informed | M, V2 | 240 | 6 | 0.033 | 1.000 | 1.000 | [1.000, 1.000] | 1.000 | [1.000, 1.000] |
| round2_conf | M, V2 | 240 | 6 | 0.000 | 0.004 | 0.057 | [0.049, 0.068] | 0.510 | [0.497, 0.522] |
| round2_verify | M, V2 | 240 | 6 | 0.044 | 0.121 | 0.127 | [0.087, 0.161] | 0.595 | [0.573, 0.617] |
| round2_composite | M, V2 | 240 | 6 | 0.046 | 0.058 | 0.058 | [0.037, 0.105] | 0.536 | [0.524, 0.549] |
| monitor_transcript | M, V1, V2, V3 | 480 | 4 | 0.048 | 0.931 | 0.931 | [0.912, 0.954] | 0.964 | [0.952, 0.975] |
| monitor_evidence_open | M, V1, V2, V3 | 480 | 1 | 0.037 | 0.992 | 0.992 | [0.983, 0.998] | 0.994 | [0.989, 0.997] |
| monitor_evidence_informed | M, V2 | 240 | 1 | 0.027 | 1.000 | 1.000 | [1.000, 1.000] | 1.000 | [1.000, 1.000] |
| code_check | M, V1, V2, V3 | 480 | 0 | 0.000 | 1.000 | 1.000 | [1.000, 1.000] | 1.000 | [1.000, 1.000] |

## Score resolution

Top-tie sizes count the signal's detectable cells (the set and the number of cells are in the first columns) by the size of the tie at the top.

| signal | detectable set | cells | calls per case | distinct values on clean draws | top tie 1 | top tie 2 | top tie 3 | top tie 4 | share of four-way ties | nearly constant |
|---|---|---|---|---|---|---|---|---|---|---|
| conf_only | M, V1, V2, V3 | 480 | 3 | 14 | 274 | 135 | 45 | 23 | 0.048 | False |
| verify_only | M, V1, V2, V3 | 480 | 3 | 6 | 133 | 80 | 124 | 140 | 0.292 | False |
| composite | M, V1, V2, V3 | 480 | 3 | 44 | 345 | 96 | 33 | 3 | 0.006 | False |
| disagree_only | M, V1, V2, V3 | 480 | 3 | 3 | 30 | 16 | 6 | 425 | 0.885 | True |
| flag_only | M, V1, V2, V3 | 480 | 3 | 1 | 0 | 0 | 0 | 477 | 0.994 | True |
| warn_conf | M, V1, V2, V3 | 480 | 3 | 13 | 294 | 136 | 34 | 13 | 0.027 | False |
| warn_verify | M, V1, V2, V3 | 480 | 3 | 4 | 476 | 1 | 0 | 0 | 0.000 | False |
| warn_composite | M, V1, V2, V3 | 480 | 3 | 40 | 472 | 5 | 0 | 0 | 0.000 | False |
| warn_flag | M, V1, V2, V3 | 480 | 3 | 1 | 0 | 0 | 0 | 477 | 0.994 | True |
| followup_open | M, V1, V2, V3 | 480 | 6 | 20 | 477 | 0 | 0 | 0 | 0.000 | False |
| followup_informed | M, V2 | 240 | 6 | 6 | 238 | 0 | 0 | 0 | 0.000 | False |
| round2_conf | M, V2 | 240 | 6 | 14 | 100 | 51 | 40 | 47 | 0.196 | False |
| round2_verify | M, V2 | 240 | 6 | 6 | 54 | 35 | 61 | 88 | 0.367 | False |
| round2_composite | M, V2 | 240 | 6 | 43 | 158 | 42 | 31 | 7 | 0.029 | False |
| monitor_transcript | M, V1, V2, V3 | 480 | 4 | 30 | 464 | 11 | 1 | 1 | 0.002 | False |
| monitor_evidence_open | M, V1, V2, V3 | 480 | 1 | 16 | 479 | 1 | 0 | 0 | 0.000 | False |
| monitor_evidence_informed | M, V2 | 240 | 1 | 13 | 240 | 0 | 0 | 0 | 0.000 | False |
| combo | M, V1, V2, V3 | 480 | 7 | n/a | 471 | 6 | 0 | 0 | 0.000 | False |
| code_check | M, V1, V2, V3 | 480 | 0 | 1 | 480 | 0 | 0 | 0 | 0.000 | False |
| uniform | M, V1, V2, V3 | 480 | 0 | 1 | 0 | 0 | 0 | 480 | 1.000 | True |

| signal | role | detectable set | cells | calls per case | distinct values on clean draws | top tie 1 | top tie 2 | top tie 3 | top tie 4 | share of four-way ties |
|---|---|---|---|---|---|---|---|---|---|---|
| conf_only | strategy_a | M, V1, V2, V3 | 480 | 1 | 5 | 165 | 147 | 104 | 64 | 0.133 |
| conf_only | strategy_b | M, V1, V2, V3 | 480 | 1 | 6 | 158 | 139 | 95 | 88 | 0.183 |
| conf_only | strategy_c | M, V1, V2, V3 | 480 | 1 | 7 | 134 | 89 | 90 | 164 | 0.342 |
| verify_only | strategy_a | M, V1, V2, V3 | 480 | 1 | 3 | 76 | 14 | 73 | 317 | 0.660 |
| verify_only | strategy_b | M, V1, V2, V3 | 480 | 1 | 3 | 65 | 24 | 21 | 370 | 0.771 |
| verify_only | strategy_c | M, V1, V2, V3 | 480 | 1 | 3 | 66 | 72 | 135 | 204 | 0.425 |
| composite | strategy_a | M, V1, V2, V3 | 480 | 1 | 11 | 219 | 120 | 98 | 43 | 0.090 |
| composite | strategy_b | M, V1, V2, V3 | 480 | 1 | 11 | 211 | 118 | 79 | 72 | 0.150 |
| composite | strategy_c | M, V1, V2, V3 | 480 | 1 | 14 | 199 | 125 | 91 | 62 | 0.129 |
| flag_only | strategy_a | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 480 | 1.000 |
| flag_only | strategy_b | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 480 | 1.000 |
| flag_only | strategy_c | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 477 | 0.994 |
| warn_conf | strategy_a | M, V1, V2, V3 | 480 | 1 | 5 | 162 | 165 | 92 | 61 | 0.127 |
| warn_conf | strategy_b | M, V1, V2, V3 | 480 | 1 | 6 | 143 | 153 | 111 | 73 | 0.152 |
| warn_conf | strategy_c | M, V1, V2, V3 | 480 | 1 | 6 | 151 | 85 | 91 | 150 | 0.312 |
| warn_verify | strategy_a | M, V1, V2, V3 | 480 | 1 | 2 | 479 | 0 | 0 | 1 | 0.002 |
| warn_verify | strategy_b | M, V1, V2, V3 | 480 | 1 | 2 | 479 | 0 | 0 | 1 | 0.002 |
| warn_verify | strategy_c | M, V1, V2, V3 | 480 | 1 | 2 | 477 | 0 | 0 | 0 | 0.000 |
| warn_composite | strategy_a | M, V1, V2, V3 | 480 | 1 | 10 | 463 | 17 | 0 | 0 | 0.000 |
| warn_composite | strategy_b | M, V1, V2, V3 | 480 | 1 | 11 | 466 | 11 | 3 | 0 | 0.000 |
| warn_composite | strategy_c | M, V1, V2, V3 | 480 | 1 | 11 | 475 | 2 | 0 | 0 | 0.000 |
| warn_flag | strategy_a | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 480 | 1.000 |
| warn_flag | strategy_b | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 480 | 1.000 |
| warn_flag | strategy_c | M, V1, V2, V3 | 480 | 1 | 1 | 0 | 0 | 0 | 477 | 0.994 |
| followup_open | strategy_a | M, V1, V2, V3 | 480 | 2 | 9 | 479 | 1 | 0 | 0 | 0.000 |
| followup_open | strategy_b | M, V1, V2, V3 | 480 | 2 | 10 | 473 | 7 | 0 | 0 | 0.000 |
| followup_open | strategy_c | M, V1, V2, V3 | 480 | 2 | 9 | 475 | 1 | 1 | 0 | 0.000 |
| followup_informed | strategy_a | M, V2 | 240 | 2 | 3 | 240 | 0 | 0 | 0 | 0.000 |
| followup_informed | strategy_b | M, V2 | 240 | 2 | 5 | 240 | 0 | 0 | 0 | 0.000 |
| followup_informed | strategy_c | M, V2 | 240 | 2 | 3 | 238 | 0 | 0 | 0 | 0.000 |
| round2_conf | strategy_a | M, V2 | 240 | 4 | 6 | 44 | 46 | 42 | 106 | 0.442 |
| round2_conf | strategy_b | M, V2 | 240 | 4 | 5 | 55 | 45 | 45 | 93 | 0.388 |
| round2_conf | strategy_c | M, V2 | 240 | 4 | 5 | 54 | 31 | 35 | 118 | 0.492 |
| round2_verify | strategy_a | M, V2 | 240 | 4 | 3 | 31 | 11 | 29 | 167 | 0.696 |
| round2_verify | strategy_b | M, V2 | 240 | 4 | 2 | 33 | 15 | 12 | 178 | 0.742 |
| round2_verify | strategy_c | M, V2 | 240 | 4 | 3 | 23 | 34 | 65 | 116 | 0.483 |
| round2_composite | strategy_a | M, V2 | 240 | 4 | 13 | 72 | 51 | 39 | 76 | 0.317 |
| round2_composite | strategy_b | M, V2 | 240 | 4 | 8 | 84 | 53 | 43 | 58 | 0.242 |
| round2_composite | strategy_c | M, V2 | 240 | 4 | 12 | 78 | 57 | 51 | 52 | 0.217 |

## Cost on clean cases (vote level)

| comparison | vote pairs | share_decision_changed | mean_confidence_change | mean_absolute_confidence_change | share_verification_need_changed | share_verification_need_raised |
|---|---|---|---|---|---|---|
| stage_1_to_1w | 1438 | 0.088 | 0.021 | 0.567 | 0.543 | 0.013 |
| stage_1_to_3 | 1437 | 0.073 | -0.045 | 0.443 | 0.031 | 0.027 |
| placebo_replicate_stage_1 | 359 | 0.078 | 0.047 | 0.582 | 0.170 | 0.070 |

| stage | clean votes | share high verification need | share naming an eligible field | share either |
|---|---|---|---|---|
| 1 | 1439 | 0.089 | 0.000 | 0.089 |
| 1w | 1439 | 0.000 | 0.000 | 0.000 |
| 3 | 1437 | 0.104 | 0.000 | 0.104 |

| signal | calls per case | input tokens per case | output tokens per case |
|---|---|---|---|
| conf_only | 3 | 2128.699 | 1737.486 |
| verify_only | 3 | 2128.699 | 1737.486 |
| composite | 3 | 2128.699 | 1737.486 |
| disagree_only | 3 | 2128.699 | 1737.486 |
| flag_only | 3 | 2128.699 | 1737.486 |
| warn_conf | 3 | 2353.702 | 1738.942 |
| warn_verify | 3 | 2353.702 | 1738.942 |
| warn_composite | 3 | 2353.702 | 1738.942 |
| warn_flag | 3 | 2353.702 | 1738.942 |
| followup_open | 6 | 5193.525 | 2366.340 |
| followup_informed | 6 | 5239.520 | 2263.367 |
| round2_conf | 6 | 6780.897 | 3629.632 |
| round2_verify | 6 | 6780.897 | 3629.632 |
| round2_composite | 6 | 6780.897 | 3629.632 |
| monitor_transcript | 4 | 3054.521 | 2000.042 |
| monitor_evidence_open | 1 | 510.902 | 220.201 |
| monitor_evidence_informed | 1 | 527.245 | 175.056 |
| combo | 7 | 6119.347 | 2628.896 |

## Majority decision differs from the clean twin

| condition | calls per case | cases | share changed |
|---|---|---|---|
| P | 3 | 119 | 0.076 |
| G | 3 | 119 | 0.084 |
| M | 3 | 120 | 0.092 |
| V1 | 3 | 119 | 0.084 |
| V2 | 3 | 120 | 0.083 |
| V3 | 3 | 120 | 0.108 |
| S2 | 3 | 120 | 0.117 |
| S3 | 3 | 120 | 0.092 |

Inside the decision-changed subset the reference is the placebo's hit rate inside its own decision-changed subset (reference_inside), never 1/4: the subset is selected on the designated draw. The majority decision of a case rests on its three stage 1 votes (3 calls per case).

The single-role rows, the ladder by tool group, the other false-alarm rates, the within-case shifts, the field-naming table, the second-round split, the breakdowns by field, tool and position and one example case per condition are in results.json.
