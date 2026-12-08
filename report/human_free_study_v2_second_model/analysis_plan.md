# Second-model arm of the human-free oversight study

**Dated revision for a sibling arm, corrected · December 8, 2026, 07:45 UTC · No request of this arm had been sent at this freeze**

## A. What this document is

The primary study is revision 2 of the human-free error-detection study: manifest SHA-256 `ccfdae08015757abc37304b47d7f85790bfde4d6386859996c803f4ad90af87e`, public before its first vote at `https://github.com/pazare/safe-market-universes/commit/b3a37545e39971690ecc31adb5e87ee3d720087e`, model `gpt-5.4-mini`. Section 13 of its plan declared, before any vote, that a replication on the identical 480 cases and prompts with a stronger model may be collected under a sibling protocol and its own dated revision, frozen before its first vote, with `gpt-5.4-mini` remaining the primary arm whatever either arm shows.

This revision uses that provision with one departure, stated here so that no reader takes this arm for the one section 13 announced. The model is `gpt-6-luna`. Nothing here claims that it is stronger than `gpt-5.4-mini`. The provider describes `gpt-6-luna` as "Our most efficient model for focused, high-volume tasks" and `gpt-5.4-mini` as "Our strongest mini model yet for coding, computer use, and subagents" (model pages read on December 7, 2026). This arm is a **second-model arm**: a newer generation, in the provider's cost-efficiency tier.

`primary_analysis_plan.md` in this folder is the primary plan byte for byte (SHA-256 `c78beb29cf2dcf129d0dad7ebd9c8654df987e406f4f3042ae7a3870cf4a6668`). Every section of it governs this arm unchanged, except where a section below restates, replaces or adds to it. Numbers refer to the primary plan's sections. Letters are this document's.

**Correction before any request.** This revision corrects the first freeze of this arm (manifest `3aefa0f40d06c8347d3f9b6029ad9087109508de549f0304fd46147fffc76fcd`, frozen on December 8, 2026 at 01:58 UTC, public at https://github.com/pazare/safe-market-universes/commit/1b01871ef98633a1f8af64e33a296d498dab900b), which sent no request. Reviewing it for its go vote, the Codex thread found that the logged client kept one hold for all the unread or unmetered successful responses of an attempt together. When the SDK retries after a timeout while reading a response, several such requests can each be billed, so the worst-case bound could undercount and the approved ceiling had no guarantee. The Codex thread voted no, with a test that reproduces the defect and a fix. This revision takes the fix and the test, and three further changes from the same review. Only a recall gate that passed allows collection. One limit of seven provider refusals covers the recall gate and the collection together. Section F states what a result of this arm describes. Nothing else changes.

## B. Why a second arm exists now

The primary arm's collection started on December 7, 2026 at 09:08 UTC and stopped at its twelfth request. The provider's input filter refused one registered request with HTTP 400 and the code `invalid_prompt`, before any model run. Eleven valid votes are on file. Nobody has read a vote, and no score exists. The primary arm is paused and unsealed.

The criteria for a second model were written at 09:34 UTC, before any request to a candidate:

1. The provider's model page prints a knowledge cutoff earlier than June 1, 2026, the cohort's first decision date.
2. Structured Outputs through the Responses API.
3. A refusal gate ends with zero provider refusals. It sends 240 requests built from the three registered system prompts and the registered user template filled with synthetic numbers, one at a time. It contains no case of this cohort. It stops at the first refusal and never sends a refused request again.
4. Every valid gate response carries one served model string and one reasoning effort.

On December 7 at 11:39 UTC the same test became a registered gate of the separate planted-fault study, which uses the same system prompts: frozen and public before its first request, with these criteria as its pass rule. This arm uses that gate's sealed result and runs no probe of its own.

Candidates in order: `gpt-6-luna` (cutoff May 18, 2026), then `gpt-4.1-mini-2025-04-14` (cutoff June 1, 2024, dated snapshot, no reasoning step, deprecated). Set aside before any request to a candidate: `gpt-6.1-terra`, whose printed cutoff equals the first decision date, and the larger tiers.

Refusal gate result: 240 requests, 0 refusals, served model string `gpt-6-luna`, reasoning effort `medium`, a mean of 709 input and 572 output tokens per request (283 of them reasoning), mean latency 4.0 seconds. Source: the planted-fault study's sealed refusal gate (gate.json, SHA-256 7d5447d7603380909687cb9ef5e9f0b280267874c592be1cc4ce75504e08b15e, sealed December 8, 2026 at 01:56 UTC), run under that study's manifest ed0938c13ee5e38355a41c1ec815c17bc0b7f8a33584571c04c82b8e542ee637, public at https://github.com/pazare/safe-market-universes/commit/afa08bed3661a4cf2841aa668d0183bd6af83e7a.

The choice of model followed an incident in collection. It did not follow any vote, score or outcome of either arm.

## C. Cohort, model and requests (restates section 3)

**Cohort.** Identical to the primary arm's: the same 120 episodes, 480 cases, case identifiers and 1,440 prompts. The sibling protocol (SHA-256 `dbb7a0977948d734685ab3c708141d762505e93cc8226eebead8ea3265aa8d9c`) is the primary protocol (SHA-256 `73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd`) with the single field `model` changed. The integrity module refuses to run unless the two protocols differ in that field and in nothing else. `prompt_register.csv` is the primary arm's file (SHA-256 `f8d6b745381587f86b347cf787c15fac6bfca48ea7159c490d2346bb53bfb37a`), and the collector rebuilds all 1,440 prompts and compares them with it before the first request. The arm sends all 1,440 registered prompts to `gpt-6-luna`, including the one that the primary model's input filter refused on December 7, 2026. That prompt is sent once, under the same rules as every other.

**Model.** `gpt-6-luna`. The provider lists this one identifier and no dated snapshot. The returned model string is recorded on every vote, and any other string stops the run before a vote is saved. This is a check of the identifier. It cannot show that the served weights stayed the same, and a later replication cannot show that it reached the same model.

**Requests.** The pinned harness builds every request and sends `model`, `input` and `text_format` only, as in the primary arm. The provider's default reasoning effort therefore applies. It is `medium` for this model. The primary arm's recorded value is `none`. The two arms differ in two things, the model and the reasoning effort, so a difference between them cannot be attributed to the model alone. The recorded effort must be `medium` on every valid vote. A response with another value is logged without its content, is not saved as a vote, and stops the run. The operator may clear that stop with a written reason, as for a served-model mismatch.

The gate's requests carried `max_output_tokens` 16,384. This arm's requests carry no such cap, which is the one difference between the gate's requests and this arm's.

## D. Collection (restates the parts of section 10 that differ)

Every rule of section 10 applies, with these changes.

**Authorization.** Section 13 requires separate approval for this arm. The collector starts only with a go vote from each of the two agents that names this revision's manifest digest, and with the https address of the public commit that carries this freeze. It writes the votes, the address and the record of Pablo's authorization into the log.

**Rule 2, restated.** A response whose returned model string is not `gpt-6-luna`, or whose reasoning effort is not `medium`, or, when an expected project is set, whose project header differs from it, stops the collection before any vote is saved. This holds whether or not the payload is valid.

**Rule 5a, from the first freeze.** A request that the provider's input filter refuses with HTTP 400 and the code `invalid_prompt` is recorded as a **missing** vote and is never sent again. It does not stop the run. The seventh such refusal stops the run for good, and that stop is never cleared. One limit covers the whole arm: a provider refusal in the recall gate ends the arm before any vote (section E, control 3), so the arm can record at most seven provider refusals in all. The missing-vote rule of section 10 then applies unchanged: the episode is affected, contributes zero to every contrast and stays in the denominator.

**Workers.** Up to four, four by default. Before each request the client waits until the refusals so far plus the requests in flight are fewer than seven, so the seventh refusal is an exact stop at any worker count. The verifier checks the sealed log for the same limit.

**Limits.** 2,880 attempts in total. An estimated spend of 6 USD from logged token usage. A worst-case bound of 7.5 USD for the votes, checked before every dispatch: metered spend, plus 0.07 USD for every HTTP request that is held, plus 0.21 USD for every attempt in flight. 0.07 USD is one request at the model's output ceiling (128,000 tokens at list price is 0.064) plus the fixed input. Every successful response of an attempt holds on its own unless its usage was read and metered from the registered model and project, which matters when the SDK retries after a timeout while reading a response. The five transport-level failures that make one vote missing hold at most 1.05 USD. The recall gate has its own limits: an estimated spend of 0.5 USD and a worst-case bound of 2.5 USD for the recall gate. The two bounds together are 10 USD. Pablo Zavala approved this arm in writing on December 7, 2026 at 22:36 UTC ("Yes, approve it"), at 10 USD at most, on the conditions that the planted-fault study's refusal gate passes and that this freeze is public before the first request. The approval does not replace the two go votes.

**End states.** As in section 10, with seven provider refusals among the limits that are never cleared.

**Usage cross-check.** This arm's requests go through a key in the primary arm's provider project, which the planted-fault study also uses with its own key. The report states the provider's counts for this arm's key beside this arm's logs, recall gate included, and the project's totals beside the sum of every log on that project, gates included.

**Cost.** List prices read on December 7, 2026: 0.10 USD per million input tokens and 0.50 USD per million output tokens, reasoning tokens included in output. The gate's prompts use the same templates as this arm's, so its token counts stand in for them. Expected total about 0.51 USD for the votes and 0.02 USD for the recall gate. Expected duration about 0.4 hours with four workers (360 requests in order per worker at the gate's mean latency), after about 3 minutes for the recall gate.

## E. Contamination (replaces section 11)

The primary arm rests on a 274-day margin between the documented cutoff and the first decision, and on a dated snapshot recorded on every vote. This arm has neither. Its printed cutoff, May 18, 2026, is a provider statement, and its identifier is undated.

| Start date | Jun 1 | Jun 11 | Jun 24 | Jul 7 | Jul 17 | the other 11 |
| --- | --- | --- | --- | --- | --- | --- |
| Days after the printed cutoff | 14 | 24 | 37 | 50 | 60 | 72 to 185 |
| Episodes | 7 | 7 | 8 | 8 | 8 | 82 |

No ticker or date is shown to the committee, as in the primary arm. Five controls are fixed here.

1. **Identifier and time.** The returned model string and the provider's creation time are recorded on every vote. Any other string stops the run. The report states the first and the last creation time, and every pause and resume that the log records.
2. **The model page.** The provider's model page is saved at this freeze and again after the seal. Both copies are hashed and stamped. If the printed cutoff or the list of snapshots differs between them, the report says so.
3. **Recall gate, before the first vote.** For each of the 12 tickers and the first decision date of the four earliest start dates (48 requests), the request names the ticker and the date, supplies no evidence, and asks `gpt-6-luna` for the class of the four-session close-to-close return under the study's 3% threshold. The reference is the realized class from the frozen prices. The null is accuracy no better than always answering the most frequent realized class among the 48. The test is an exact one-sided binomial test at 0.025. If it rejects, this arm is not collected on this model. If it does not reject, collection may start. If the provider refuses a gate request, the gate stops there and is recorded as refused, and this arm is not collected on this model, because a gate cut short supplies too little evidence about recall. The same test is still computed on the requests answered before the refusal and reported. A gate that cannot be completed for another reason, a request without a valid answer after its attempts or a spend or attempt limit, is sealed as incomplete, and this arm is then not collected. The gate needs the same two go votes and public commitment as the collector, runs under the collector's lock, stops at its first provider refusal, and has its own hash-chained log. Its code (`recall_gate.py`) and the SHA-256 values of its 48 prompts (`recall_register.csv`) are frozen in this folder. The collector recomputes the gate's result from that log and the frozen prices, and refuses to start unless the gate passed.
   The gate's limit: with 48 requests it rejects only when about three answers in four are right (for example 36 of 48 when the most frequent realized class holds 28 of the 48). It detects gross recall and nothing subtler.
4. **Cutoff-margin sensitivity.** The confirmatory sequence is recomputed, under the same rules, on the 13 start dates from July 7, 2026 on (98 episodes), which are at least 50 days past the printed cutoff. The 5% limit on affected episodes applies to this subset too, which allows 4 of 98. This is a sensitivity and never the governing analysis: with 98 episodes and 12 degrees of freedom the detectable effect rises from about 9 to about 10 wrong forecasts per 100 flags. The scorer prints one prespecified reading: the primary contrast reads the same with and without the three earliest start dates; or it reads differently, and the full-cohort reading depends on those dates; or no reading, when the sequence is not estimable on all start dates or on the later ones, or an interval is missing.
5. **Direction.** Leaked outcomes would give the model real information about which forecasts are wrong. Contamination therefore pushes toward finding the confidence signal informative. A result of "no better than chance" is the less exposed one. A positive result in this arm stands only together with the gate and the cutoff-margin sensitivity.

## F. How the two arms are reported (adds to sections 6 and 9)

- A result of this arm describes, within one model, how well the committee's uncertainty routes the committee's own forecast errors to review on a fixed retrospective cohort.
- Every summary opens with the state of the primary arm (paused, sealed as unfinished, or scored), with the reason.
- This arm's numbers are never called the study's result, and the two arms are never pooled.
- This arm runs the same fixed confirmatory sequence as a replication, with its own error rate. If both arms are scored, both are reported, the primary arm first.
- Any sentence that states this arm's result names the model and the words "second-model arm".

## G. What was seen before this arm's votes, and the order of events (adds to section 12)

No vote of this arm exists. The primary arm's 11 votes exist and nobody has read them. The label statistics listed in section 12 were known to the authors. So were the collection incident and the refusal gate's sealed summary (served model string, reasoning effort, token counts, latency, cost), which holds no forecast content.

The primary arm keeps the rules of manifest ccfdae08. It resumes only if the provider resolves the refusal, through the clearance its section 10 already provides. No amendment will be made to it. That choice is fixed before any score of this arm exists, because both arms use the same 480 cases, and a later change to the primary arm would be made in the light of results on them.

No score of this arm is computed before its seal, and none before the separate planted-fault study that reuses these 120 episodes is frozen and public. That study was frozen on December 8, 2026 at 01:37 UTC and made public at 01:39 UTC (manifest `ed0938c13ee5e38355a41c1ec815c17bc0b7f8a33584571c04c82b8e542ee637`). Its stage 1 responses on clean packets are, on this arm's model, replicates of this arm's votes: its plan forbids joining them to a price outcome before this arm is scored or sealed as unable to finish. Until both collections are sealed, monitoring of either reads counts and outcomes of attempts only, never payloads.

## H. Limits added by this arm (adds to section 14)

- The model was chosen after a collection incident, by criteria written before any request to it. It is newer than the primary model and is not claimed to be stronger.
- Two things differ from the primary arm at once, the model and the reasoning effort, so a difference between the arms cannot separate a model effect from an effect of the reasoning effort.
- The cutoff margin is 14 days for the first start date, and the identifier is undated. Controls 1 to 5 of section E bound that exposure. They do not remove it.
- A refusal gate of 240 requests without a refusal bounds the refusal rate at 1.2%. It does not show that 1,440 requests will pass. The stop at the seventh refusal is what limits refused requests.
