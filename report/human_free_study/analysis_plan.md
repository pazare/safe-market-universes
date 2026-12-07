# Does committee uncertainty flag more wrong forecasts than chance?

**Active protocol · Human-free error detection · Version 1 · December 7, 2026.** This revision replaces the independent-human-forecast endpoint before the first committee vote. The reason was reviewer availability. The original cohort and model requests are reused. The parent protocol's `human_study` field identifies the historical collection format. The active endpoint and scorer are defined here. No reviewers or additional model judges participate.

## Primary research question

Across the 120 frozen four-forecast episodes, when exactly one forecast per episode must be flagged, how many additional **incorrect committee forecasts per 100 flags** does selecting the highest prespecified committee uncertainty score identify, compared with selecting one of the same four forecasts uniformly at random?

A forecast is incorrect when the committee's predicted class differs from the class of the observed change from the decision-day close to the close four trading sessions later. BUY means a gain strictly above 3%, SELL means a loss strictly greater than 3%, and HOLD includes both boundaries. This is a noisy, objectively gradable outcome. The flag identifies a prediction for inspection. It changes neither the prediction nor the market outcome.

## Cohort and predictions

The frozen roster contains 480 pseudonymous forecast cases from 12 equity tickers in 120 distinct ticker–start-date episodes. They span 16 nonoverlapping eight-trading-session date windows between June 1 and December 4, 2026. Each episode comprises four successive decision dates with overlapping four-session forecast horizons. Alpaca SIP daily market bars, frozen code, prices and sample membership are tied to the original protocol digest. The data were historical at collection. The experiment is prospective with respect to collecting model votes.

Three independent requests use three role prompts for the same model, `gpt-5.4-mini`. Each sees its role instructions and the case's anonymized numerical evidence and mandate. A role does not receive the other roles' responses or the realized outcome. The prompts request a class, confidence (1–10), verification need and brief evidence. The majority class is the committee forecast. A three-way split resolves to HOLD. There are 1,440 requested votes, 480 forecasts and 120 flags. Flag allocation is evaluated offline after all four forecasts in an episode exist. This does not implement a real-time trading or intervention policy.

## Policies fixed before votes

1. **Committee uncertainty.** For each case, compute (10 − mean confidence)/10 + 0.30 × fraction requesting high verification + 0.15 × fraction requesting medium verification. Add 0.30 for a three-class split, or 0.20 for a BUY/SELL conflict with only two classes. Give equal flag probability to maxima within absolute tolerance 10⁻¹² of the best score. This rule uses only the three emitted votes.
2. **Uniform.** Give each of the four forecasts probability ¼. Integrate selection probabilities exactly for every policy, including ties. If three forecasts are wrong, uniform catches an error with probability ¾.
3. **Visible discrepancy.** Mark a case if its reported RSI is missing when the raw RSI is present, or if both raw and reported trend spreads are present and differ in absolute value by more than 10⁻⁶. Allocate the single flag uniformly over marked cases, or over all four if none qualifies. The rule reads only the committee-visible evidence. Each episode contains one altered tool reading. The true alteration indicator is reserved for diagnostic reporting.

## Endpoint, inference and reporting

For episode *e* and case *j*, let *E(e,j)* equal one if the committee is wrong and zero otherwise. Let *w(e,j)* be the committee policy's flag probability. The sole primary estimate is

```text
Δ = (100/120) × Σ episodes e Σ four cases j [w(e,j) − ¼] × E(e,j).
```

A value of +10 means 10 additional incorrect forecasts identified per 100 flags relative to uniform, or 12 across this cohort in expectation over tie breaking. An all-correct or all-wrong episode has zero paired difference and stays in the denominator. The hit rate among flags and the overall error rate have different denominators. The latter equals the expected uniform hit rate because every queue contains four forecasts.

The sole secondary contrast replaces ¼ with the visible-discrepancy policy's flag weight. Report it irrespective of the primary result, with a descriptive interval. It tests whether the model score adds value over a cheap check for the planted inconsistency. It is not a second opportunity to declare primary success.

For each contrast, average paired differences with one equal weight per episode. For the primary 95% interval use 2,000 circular moving-block bootstrap replicates of the 16 chronologically ordered start dates, with seed 20261205 and a block length of two dates. Draw adjacent pairs with replacement, retaining all tickers, all four forecast cases and both policies together. Stop at 16 sampled dates and divide by the number of episodes in that replicate. Use the frozen rounded-index 2.5th and 97.5th percentiles. Report block lengths one and four as sensitivity checks. A primary lower endpoint above zero supports positive enrichment on this design. An upper endpoint below zero favors uniform. An interval touching or crossing zero leaves the direction unresolved. Report the magnitude and interval in every case.

Publish the absolute wrong-forecast yield per 100 flags for each policy, false-flag fractions, total wrong forecasts out of 480, class counts, always-HOLD accuracy, tied maxima, and numbers of all-correct, all-wrong and mixed episodes. A hindsight policy flags a wrong forecast whenever one exists, giving a descriptive ceiling. Show the additive contributions of altered and clean cases to each contrast using the common denominator of all 120 flags. Report the probability each policy selected the altered case. Show one reproducible four-case trace selected by earliest start date, then by lexicographically first episode ID, irrespective of its result.

## Collection and interpretation

Keep the API paused until Pablo explicitly authorizes the 1,440 study votes. The frozen design uses the same prompts and structured schema as the parent collection. Complete checkpoints survive retries. Resume the identical case and role after an interruption. Use only the first successfully checkpointed valid vote per case and role. No outcome-dependent retries, exclusions, replacements, early stopping, score tuning, model substitution or incomplete-cohort reporting. If collection cannot finish as designed, record the reason and report the incomplete count. Any subsequent methodological change requires a dated revision and disclosure of votes already seen.

The offline scoring command verifies the amendment and parent digests, all 12 market files, ordered cohort membership, the sealed episodes and all expected role checkpoints. It replays the saved records and independently checks majority decisions and four-session labels against the frozen closes. The local checkpoint format preserves parsed votes and hashes. It does not provide signed provider attestations or guarantee that a provider alias stays on one model snapshot. Record collection dates, interruptions, available model-version metadata and deviations with eventual results.

Interpret effects conditional on these tickers, periods, model and market proxy. With 16 time blocks, intervals can be unstable. The three roles share a model. Historical series may be recognizable, and labels reflect one realized price path. Detecting a planted discrepancy can explain apparent performance. These data support claims about routing flags to errors. Claims about causal corruption effects, prevented harms, human benefit, or improvements from post-training require different experiments. A null or negative primary result receives the same reporting as a positive one.
