# Changelog: planted evidence faults (Experiment 2)

Every entry predates the freeze and any model response to a cohort packet in this experiment. Reviewers were AI agent sessions. No reviewer and no designer had read an output of Experiment 1.

## Draft 1 to draft 2 (December 7, 2026)

| Change | Reason |
|---|---|
| `trailing_pe`, `reported_trailing_pe` and `valuation_tool.status` are excluded from faults and from the script, and every text names them as normal. | Reading the feed code showed that all 480 clean packets already carry a null P/E and a "missing" status. A rule such as "any reported copy is null" was true in every packet, and a question such as "is any reading missing" had the answer yes everywhere. |

## Draft 2 to draft 3 (December 7, 2026), after an eight-session attack and one methodological read

| Change | Reason |
|---|---|
| The experiment's question is stated as its own question. It no longer claims to test the statement about wrong forecasts. | The target here is a faulted packet. Experiment 1 tests the statement about wrong forecasts. The two can come apart. |
| Five eligible fields in place of seven. | `pct_from_52w_high` has a third copy that equals it in 245 of 480 packets, so a "consistent" shift broke an identity. `max_single_day_drop_90d` is nearly constant within an instrument, so a shift in its own unit vanished or exploded. |
| A shift is measured in the standard deviation within the case's own instrument. | With the pooled standard deviation, 30% of one-unit shifts and 66% of three-unit shifts had only one valid direction, almost always toward a riskier-looking reading. A score that follows how risky a reading looks would then pass as fault detection. In that seven-field draft, within-instrument units left one direction only in 1.3%, 4.8% and 22.3% of case-fields at 0.25, 1 and 3 units. |
| Eight conditions: `G` (true gap) is new, and the consistent shift becomes `S2` and `S3`, mirroring the position, field and sign of `V2` and `V3`. | A shifted copy shows an unusual value as well as a conflict. The `V` minus `S` contrast separates the conflict from the value, and `G` and `M` show no value at all. |
| The four detectable conditions take the four positions of an episode in a random order. | It makes the swap patterns of an episode equally likely under the null, which the exact episode-swap test needs, and it balances positions inside every episode. |
| Every text rewritten. Two open texts added (Q0, E0). One 0 to 100 scale and one key order, score last, for every asked schema. | The informed texts name the fault classes, so their hit rates measure compliance with a described check. Open texts measure what the model reports without being told what to look for. A score produced before its reason invites a default value. |
| An open follow-up and an open evidence monitor on every version. The informed follow-up, the informed evidence monitor and the second round only on subset A. 21,720 requests. | The open rungs carry the key secondaries. The informed rungs and the second round are contrasts, and subset A keeps their cost inside the budget. |
| The t interval over 120 episode means governs. The pooled convolution test is removed. An exact episode-swap permutation test and per-condition exact tests support it. | The four detectable conditions of an episode reuse the same clean draws, so their hits are positively correlated under the null. The pooled convolution rejected 4% to 7% of the time at a nominal 2.5% in three independent simulations. It stays valid for one condition at a time. |
| The "no better than chance" reading needs the pooled interval below 0.35, no single condition rejecting, and robustness to missing cells counted as hits. | A pooled average below 0.35 could hide one fault type caught at twice chance, and missing cells set to 1/4 pull an equivalence statement toward its claim. |
| `verify_only` is the first key secondary. | The frozen role prompt defines confidence as the probability that the chosen class is correct and gives evidence checking to `verification_need`. |
| Spend rule aligned with Experiment 1's: 0.60 USD held per request with unknown billing, a cap tied to Experiment 1's logged worst case, a run-wide pause after four consecutive transport failures, at most 12 workers, SDK retries off, no request parameter beyond model, input and schema. | The first build held 1.25 USD per attempt with no run-wide breaker, so about 25 timeouts ended the run for good. A separate output-token limit would have made the requests differ from Experiment 1's. |
| A smoke test before the freeze on consistent synthetic packets, with declared malfunction criteria. | Schemas, chaining and the spend bound need one live check, and no cohort case may be shown before the freeze. |
| Placebo gate at 0.01 divided by the number of gated signals, with deterministic identity checks at the seal. | At 0.01 per signal the gate stopped a correct harness in 3% to 10% of simulated studies, and it could not see a placebo answered from the clean draw's record. |
| Catch-rate thresholds defined on attained values, with the realized false-alarm rate in every cell. | Integer-valued scores collapse several percentile thresholds onto one cut. |
| Top-tie tolerance of 1e-12 for every signal. | The imported composite score maps some equal values to floats that differ in the last place. |

## Draft 3 to draft 3.1 (December 7, 2026), from the last two refuter reports

| Change | Reason |
|---|---|
| The log records elapsed seconds per attempt. | Slow answers can then be counted by version type. |
| A cannot-finish seal. | A run stopped by the spend bound had no registered end, and the scorer refuses an unsealed folder. |
| The pooled interval is the only route to an "above chance" statement. A single condition's rejection is printed as descriptive and blocks the "no better than chance" reading. | Two routes to the same sentence raise the chance of a false one, measured before the freeze. |
| Inside the decision-changed subset the reference is the placebo's hit rate in its own decision-changed subset. | The subset is selected on the designated draw, so 1/4 is the wrong reference there. |
| The ladder by tool group for every condition. | A null or a conflict inside the tool that already carries a null may be discounted for a reason unrelated to its size. |

## Draft 3.1 to draft 3.2 (December 7, 2026), from the pre-freeze read by the session that wrote Experiment 1's plan

| Change | Reason |
|---|---|
| Every request carries `max_output_tokens` = 16,384, and the amount held for a request with unknown billing falls from 0.60 to 0.08 USD. Amounts are held only where billing is unknown as Experiment 1 defines it. | Without an output limit, a request whose billing is unknown must reserve the price of the model's full output ceiling, and a few timeouts would end a run of 21,720 requests for good. The limit is far above any expected answer, and a response cut off by it is counted as a failure. |
| Reading table: the "above chance" row ends "averaged over the four fault types". The "no better than chance" row also needs the interval's upper end at or above 0.25. | The pooled estimate is an average, and the wording must say so. An interval lying wholly below chance is a different finding from "no better than chance". |
| The episode-swap test applies the missing-cell rule again inside every swap pattern, and its null is stated as the intersection null. | A missing cell handled once, outside the swaps, makes the reference distribution depend on the observed labels. |
| The freeze records Experiment 1's state: the number of its vote checkpoints, whether its collection seal exists and the seal's SHA-256, and that its results file does not exist. The freeze refuses to run if that file exists. | The order of the two experiments is then checkable from this freeze's own manifest. |
| The null simulation uses the registered positions rule and shared clean draws, and also reports the rejection rate of the removed pooled convolution test. | The simulation must share draws exactly as the collector does, or its size estimate describes another design. |

## Draft 3.2 to draft 3.3 (December 7, 2026), after an operational event in Experiment 1's collection

No vote content of Experiment 1 was read. One fact was known: the provider's input filter refused one registered prompt among that collection's first 12 requests (HTTP 400, error code `invalid_prompt`), and that collection stopped.

| Change | Reason |
|---|---|
| A provider refusal is its own failure class: final, recorded as missing, never sent again and never reworded, with nothing held for it. Refusals are counted by stage and version type. The run stops when the count reaches a registered number. Any other HTTP 4xx still aborts the run. | A refused request is a decision of the provider's safeguard. Sending it again, or altering it until it passes, would work around that safeguard and would also change the registered prompt. A registered stop bounds how many refusals one run can cause. |
| The model alias and the served model string are one registered constant pair, used by every request builder and by the served-model check. | One place to change, one line in the manifest, and no request can name a model the check does not expect. |
| A probe mode on synthetic packets, with its own log and its own spend limit, outside every registered run. | Whether a model's input filter refuses this kind of prompt can then be measured before a freeze, on packets that are no cohort case. |

## Draft 3.3 to draft 3.4 (December 7, 2026), after an attack on the finished code

Five AI reviewer sessions attacked the harness with offline experiments, one lens each (collection under failure; design, faults and prompts; scoring and statistics; plan against code; the folder as a public artifact), and an independent refuter rechecked every finding. 91 defects were confirmed and none was refuted. No model request had been made by this experiment's code.

| Change | Reason |
|---|---|
| The plan and code are frozen and public before any model request by this experiment's code. The check of the model's input filter and the smoke test become two registered gates after the freeze, on synthetic packets. | The public repository had already stated that this experiment's plan, code and digest come before its first model request. A smoke test before the freeze broke that statement. |
| The model is `gpt-6-luna`, named in the plan. Its served model string and reasoning effort are pinned by the first valid response of the refusal gate and enforced on every later response. If the gate fails, the experiment does not run on that model and a new dated revision names another one. | Experiment 1's model refused one of its registered prompts among its first 12 requests. Stage 1 here sends the same prompts, and a refused request is never sent again. The alias names no dated snapshot, so the pair the provider returns is what gets pinned. |
| The refusal limit is 8, pinned in the code and the manifest, with an exact stop at any worker count. A refusal is remembered by the bytes of the request across keys, gates and the run, so a request with the same bytes is never sent again and counts once. | The limit lived only on the command line, the run could pass it by up to the number of workers minus one, and a placebo, whose bytes equal its clean twin's, would have been sent again after its twin was refused. |
| Within a stage, requests go out in one seeded random permutation. | The order was a hash of request bytes broken by the condition label, so every placebo went out directly before its byte-identical clean twin. |
| Each detectable condition sits at each position in exactly 30 episodes, and `P` and `G` likewise. | Positions were random per episode and balanced only on average. A signal that prefers a position, with no knowledge of any fault, then had a per-condition chance rate different from 1/4. |
| Every designated and synthetic packet satisfies every bound and identity that holds in all 480 clean packets. | One consistent-shift packet and six of the thirteen unaltered smoke packets were arithmetically impossible. |
| The reading table applies to the primary signal only. A signal whose placebo gate tripped, or with too many imputed cells, gets no confirmatory statement in any table. A "wrong way" reading is printed with its simulated null rate. Every registered contrast is computed with the paired missing rule. | The report could print a Holm rejection for a signal the plan barred from any confirmatory statement, and a reading for all 18 signals without multiplicity control. One registered contrast was not computed. |
| Provider error messages are never logged. The log keeps the status, the error type and code and a digest of the message. | A rate-limit message carries the account's organization and project identifiers, and the log is published and cannot be redacted without breaking its chain. |
| A run folder is bound to its mode, manifest, design and model pair. An outage does not use up a request's five tries. Every stopped state has a registered end. | A dry run could be resumed and sealed as a live run; a long outage could make requests missing; a paused run had no way to end. |
| Caps: 1 USD for the refusal gate, 2 USD for the smoke gate, 40 USD for the run, at most 8 workers. | The model costs a small fraction of Experiment 1's per token, and the 100 USD authorized for the study must also cover Experiment 1's arms. |
| Text D is unchanged and carries no exclusion sentence. The plan sentence that said every text carries it is corrected. | D asks nothing about the evidence. Adding the sentence would make the second round differ from the first by more than the round, which confounds the registered contrast of the two. |
| The folder is publishable as it stands, except `design.json`, which is withheld until the results and pinned by digest. Tests skip with a stated reason where the private cohort is absent. After the results the scorer runs from published files alone. | In a tree without the private cohort the tests failed and errored, and a reader could not have rerun the scorer. |
