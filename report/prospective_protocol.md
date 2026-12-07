# Prospective oversight study

When four committee decisions compete for one human review, does the committee’s uncertainty score identify the decision where a human will prevent the most errors? The unit is a four-decision episode. The primary comparison is the paired difference in net errors prevented per episode between reviewing the highest-scoring decision and choosing one uniformly. Each policy receives the same four predictions and the same independent human responses.

## What changed after v1

The 120-episode historical replay gave the committee a previous four-session outcome at the next trading session on 360 of 480 decisions. All 120 corruptions occurred in the two middle positions. Restricting random selection to those positions yielded mean regret of 0.163, compared with 0.176 for the model signal. All 480 valuation records already lacked a trailing P/E, including the 29 assigned a missing-valuation treatment. The broader 2,160-episode grid reused 209 distinct ticker/start-date windows. The 60-case audit had zero completed human ratings. The first repository commit containing the flagship scoring rule also contained its results (`e65d389`), so the available history does not independently establish when the prediction was registered.

## Design and collection

1. **Freeze the cohort.** Supply one daily `TICKER.csv` per symbol with a first column of unique, ascending `YYYY-MM-DD` session dates, then `Open,High,Low,Close,Volume`. Use consistent, documented point-in-time price data for the tickers, including at least 90 observed bars through the first decision. Set the development cutoff to the last **matured outcome date** anyone used in development. The archived cache extends through **2026-05-22**. Start strictly after the actual cutoff and set an inclusive end covering the last outcome. Keep the holdout free from model, policy and parameter selection.
2. **Choose inputs before opening results.** Freeze the date bounds, model identifier, tickers, episode count, seed and cost per review, expressed in equivalent prediction errors. Each episode uses four consecutive decision sessions and four more for outcomes to mature. The sampler selects disjoint eight-session date blocks, distributing episodes across dates before adding more tickers on one date. The operator should choose enough dates for the intended precision and document the rationale for the sample size and cost.
3. **Collect a common trace.** Three committee roles each submit an initial vote using information available by the decision date. The prior summary omits the forward outcome. One tool perturbation per episode removes a populated RSI reading or adds five percentage points to the moving-average spread. Assignment cycles through all four positions and both perturbations, balanced to the available sample. The score combines confidence, stated verification need and disagreement. Each policy ranks the same four fixed decisions. Human choices never feed back into later votes.
4. **Collect human decisions.** Assign four different reviewers to `reviewer/panel_1/` through `reviewer/panel_4/`. Give each person only their assigned folder. Within each episode, the four decisions go to four different reviewers in random order. This prevents a reviewer from seeing a later snapshot of the same ticker in the same episode. Each packet shuffles its cases and supplies pseudonymous IDs and intact as-of evidence. Keep the manifest, initial committee choices, corruption assignments and outcomes with the operator. Reviewers work independently, use only the supplied evidence, and avoid historical lookup and discussion with other reviewers.

Each reviewer enters one BUY, HOLD or SELL forecast and positive measured seconds per case in their panel’s `responses.csv`, excluding breaks. BUY means a four-session close-to-close return strictly above +3%, SELL strictly below −3%, and HOLD covers the remainder. The forecast is independent of any restriction on executing a trade. The scorer requires all four panels and matches every response to its assigned case. The protocol supplies blank response templates. Human participation and the separation of reviewers require a study operator.

## Running the experiment

Set the shell variables below to a new run directory, the market input directory, the actual date bounds, the latest exposed maturity date, the selected model, a feasible episode count and the prespecified cost. Run from the repository root. Collection uses the configured model provider for three votes per decision.

```sh
python -m src.benchmark.prospective freeze "$RUN" --market-dir "$MARKET_DIR" \
  --start "$START" --end "$END" --development-through "$DEVELOPMENT_THROUGH" \
  --model "$MODEL" --episodes "$EPISODES" --seed 20261205 --review-cost "$REVIEW_COST"
python -m src.benchmark.prospective collect "$RUN"
python -m src.benchmark.prospective packet "$RUN"
# After all four reviewers return their own completed responses.csv
python -m src.benchmark.prospective score "$RUN" --responses "$COMPLETED_PANELS"
```

Freeze writes `protocol.json` and `protocol.sha256` before voting. The manifest fixes the roster and hashes the market inputs, prompts and analysis code. Keep it private while reviewing because it maps case IDs to the study design. An external timestamped registration, using an embargo if needed, provides independent evidence of chronology. Local checksums let the operator detect changes relative to the frozen files. Collection checkpoints votes. To score, set `COMPLETED_PANELS` to a directory containing the four `panel_N/responses.csv` returns. Omit `--responses` if those forms are completed in the run’s original `reviewer/` folder. Results appear in `results.json`.

## Reading the results

On a selected case the human action replaces the initial committee action. A correction changes a wrong prediction to a right one. A harm changes a right prediction to a wrong one. Report both counts, their difference, final errors, reviews used and review seconds. A uniform choice contributes one-quarter of each of the four observed effects. Tied top scores share selection probability equally.

The primary model-versus-uniform comparison spends exactly one review under each policy. Secondary comparisons include the hand-coded rule and the middle-two position baseline. Optional review compares each rule with never reviewing after subtracting the frozen cost per review. The model spends at a maximum score of at least 0.5 and the hand-coded rule spends above zero. For uncertainty, resample adjacent pairs of market start dates while keeping all tickers and policies on a date together. Report one- and four-date block sensitivities where supported. The primary interval requires eight distinct dates, the four-date sensitivity requires sixteen. The intervals are marginal and conditional on the observed reviewers and tickers.

## Two-round Delphi review

In round one, agents independently prioritized the premature outcomes, middle-position shortcut, repeated windows and uncompleted, unblinded human audit. In round two, they reconsidered an anonymized synthesis and agreed to freeze disjoint windows, validate changes to populated evidence, balance positions, and collect independent timed human predictions on every case. They retained the distinction between mandatory triage and the choice to skip review.

Integration review identified another way future information could reach a reviewer. A single shuffled packet could still expose later snapshots from the same episode. Separating those cases across four reviewers addresses that route. The intervention still combines a human decision with access to intact evidence, so the experiment cannot isolate the human contribution from the evidence repair. Applying each policy to a fixed trace assumes that selecting a review would leave the other decisions and the reviewer’s response unchanged. An interactive policy that changes later actions requires a separate randomized online study. Record who administered the review, who received each panel, and which materials they saw before interpreting completed results.
