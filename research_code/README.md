# Whose Gain Is It?

This release accompanies *Separating Protocol from Method in Video Temporal Grounding*. It includes model replies, annotations, parser outputs and code for comparing temporal grounding scores under different protocols.

## Verify

Run these commands from the directory containing this README. Python 3.11 and the standard library suffice. No network access, model weights or video files are needed for analysis.

```sh
python verify/recompute.py
python code/analysis/parser_wording.py
python code/analysis/gain_change.py
```

The verifier prints one line per occurrence in `verify/numbers.csv`. It exits with status 1 if any measured value or checkable documentary entry disagrees. An unchecked documentary entry records a design choice or contextual statement with no separate numerical input. The two analyses run independently and overwrite their own CSV and Markdown files in `data/added/`.

Use the file, label, source line and position fields to find a number. PDF positions follow figure text order, with the panel statistic named in the key. Keys resolve through `verify/measure.py`. A leading `!` marks a documentary check, `-` a contextual constant, and `<` or `>` a bound. A tilde marks approximate prose, checked with a relative tolerance of 10%. Individual table entries use the displayed precision. The controlled gain caption takes half-widths after rounding the interval endpoints. The strict medians use ties to even. Extended STA medians and gaps use decimal half-up. QVH gaps follow the original floating-point subtraction.

## Find an experiment

Start with `data/predictions/cells.csv`. Each row points to a gzip file containing one JSON object per query. It identifies the benchmark, subset, model, prompt, input order, library and frame budget. Use the full file key to distinguish repeat experiments. The query-first order is `text_first`. The two file keys `tl` and `tl8` both identify TimeLens-8B. The 7B model uses `tl7`.

Match queries by benchmark, query ID and video. The first 1,000 queries overlap the full test set. Each record includes the raw answer, duration, annotated interval, parsed spans and IoU. Anonymity filtering masks incidental string matches consistently. For R@0.5, missing spans score zero. The paper's lenient grounding score uses `extended`. The original patterns use `lenient` and supply the timing estimates. Point hit uses the unclipped extended midpoint, falling back to the first time.

For a single paired estimate, start Python here and run

```python
import sys
sys.path.insert(0, "code/analysis")
import analysis as a
print(a.bootstrap([(1, a.controlled("tr1")), (-1, a.controlled("qwen25"))]))
```

Video bootstraps draw as many videos as observed, with replacement, retaining every query of each draw. All terms share the same sample. The ordered 51st and 1,950th estimates bound the 95% interval for 2,000 draws. The human audit resamples within annotation strata. Timing comparisons resample within video duration. `data/intervals.csv` also preserves older estimates. Use its current_table field to locate the corresponding paper table.

## Figures

### fig:paradox

Compare strict scores for Time-R1 and its base on the first 1,000 STA queries. The first panel varies video metadata on Hugging Face. The second varies order on vLLM. The blind prediction always covers the first 30% of the video.

### fig:lit

Filter the literature ledger to primary Charades-STA comparisons with a Qwen2.5-VL-7B base and R@0.5 scores. Compute the base range and median within-paper difference. Count disclosure codes once per paper.

### fig:released

Select matched method and base outputs with the same usage in the cell index. Subtract released gain from reference gain before rounding. `data/added/gain_change.md` reports signed changes and magnitudes. Each bootstrap draw also yields a median of the eleven magnitudes.

### fig:clock

The door example uses STA query 402. Compare timing ratios against the corresponding correct library, then compare strict recall on 32 frames. Closed-model replies and anonymized score inputs are in `data/timing_check/`. The release omits private packet mappings and images.

### fig:rewards

Subtract query-first from video-first scores. The training panel averages three seeds. The parser panel rescores identical answers and compares them with the independent audit. See `data/added/parser_wording.md` for reversals by wording.

### fig:precision

Compare the full Charades-TL reference with the median of six paired gains. For the remaining panels use the independent 18-wording runs. Report the 90th percentile of absolute differences between disjoint groups, and the full-STA mean and range for each small published gain.

### fig:canary

Run `python code/timing_check/timing_kappa.py` for duration-stratified estimates in `timing_out/`. Plot predicted against annotated midpoints for the 48 synthetic videos.

### fig:decomp

Use `analysis.breakdown` on the ten figure cells. Strict hits form one category. Split parsed misses by whether their midpoint falls inside the event and unparsed replies by whether they mention a time inside it.

## Tables

### tab:pairs

Compare each controlled method with its base using each model's own protocol, the method's protocol, the reference and the median of six rewordings. Use all 3,363 Charades-TL queries and the first 1,000 on STA and QVH-TL. Both MiMo checkpoints share the boxed prompt.

### tab:report

The table gives reporting recommendations. For the worked example, select Time-R1 and Qwen2.5-VL-7B on STA, average 18 wording gains and compare disjoint groups of nine.

### tab:setup

`prompts/checkpoints.csv` records model revisions, released prompts and order. The revisions transcribe the paper.

### tab:prompts

Use `prompts/wordings.json` for the reference and rewordings, the prompt files for format rules and `data/protocol_manifest.csv` for decoding caps.

### tab:versions

The protocol manifest identifies software versions. Count distinct video identifiers within each benchmark and subset. Full QVH-TL coverage is documentary because only the initial queries are distributed.

### tab:released-absolute

Read the two scores separately for each protocol. The six-template mean combines the reference, neutral instruction, lmms-eval and three rewordings. STA uses the original reference and five additional runs. TL uses six reruns.

### tab:gainsfull

Use the same comparisons as tab:pairs and require the requested syntax. Recompute the six-wording median within each draw.

### tab:stack

Compare strict recall and format compliance across libraries. Group ranges by model and all factors held fixed. The library panel includes two additional metadata omissions and the repeated base experiment. Parser, order and template ranges use the original experiment.

### tab:lmms

Use the chat evaluator for the default score. Compare the patched and unpatched runs on identical frames. The penalty-off rows use the matching decoding contrast.

### tab:validation

Use the 14 held-out timing comparisons. Divide the test median midpoint ratio by the reference median. Compare the pooled and duration-specific intervals with the tolerance band estimated from repeated correct runs.

### tab:transfer

Use the 48 timing videos with and without caller-supplied frame times. For InternVL3 and TEMPURA compare the three overlay rates and the no-overlay run at 2 fps.

### tab:nonqwen

Use `code/analysis/tempura.py` for the any-window and first-window scores after enforcing a four-second minimum. Other rows use the first parsed pair. The blind list widens one-second windows at two-second steps with the same rule.

### tab:order

The top panel reports strict recall and point hits. The cookbook row changes the prompt. The lower panel uses extended recall and averages within objective and training order.

### tab:ranks

Run `analysis.ranks("strict")` and `analysis.ranks("extended")`. Count a reversal when a pair has both possible strict orderings across the nine protocols.

### tab:reference

Subtract the median paired gain from the reference. The lower panel uses the member lists in `data/figures/tau_rungs.csv` to reconstruct gains, subtract joint sampling variance and fit the random-effects model with video covariance.

### tab:disagreement

The left panel uses independent reruns of all 18 wordings. Enumerate disjoint groups except at size six, where 20,000 splits use seed 0. The right panel compares released prompts with the original six rewordings and ranks common models using Kendall correlation.

### tab:litrows

`data/literature/ledger.csv` gives published values and source tables. Join to `codes.csv` by paper. The independent coding, screening records and code review are in the same directory. Published claims are documentary. Counts and summary statistics are recomputed.


## Repeating the experiments

Obtain the Charades videos and STA annotations from Charades and the STA project, TimeLens-Bench JSON annotations from the TimeLens project, QVHighlights videos from QVHighlights and ActivityNet Captions from ActivityNet. Retrieve checkpoints by the public model names on Hugging Face. See prompts/checkpoints.csv for controlled revisions and prompts/adapters.json for the additional methods. Videos, frames, weights and commercial model access are external. The closed-model timing data include text replies and per-trial intervals. Two Time-R1 vLLM timing examples at 2 and 1.05 fps are unavailable. The separate replication at 2 fps is labeled.

Use separate environments for the reference vLLM 0.11.0 with transformers 4.57.6 and PyTorch 2.8, vLLM 0.30.0 with 5.17.0 and 2.13, HF 5.13.0 with 2.12.1, HF 4.51.3 with 2.6, HF 4.57.6 with 2.8 and accelerate 1.6.0, and lmms-eval 0.7.3 with 5.17 and 2.14. The metadata follow-up uses 5.24.1. Generation also requires the corresponding processor, video loader, decord and model dependencies. The synthetic generator uses its own video encoding dependencies. data/protocol_manifest.csv records the initial study's detailed settings. For later runs use cells.csv and the adapter flags.

Set VTG_DATA_ROOT to the benchmark tree shown in code/generate/vtg_gen_rb.py. VTG_CANARY_DIR and VTG_QVH_VIDEOS override separate inputs. Use the same released adapter twice, once with the base weights and once with the method weights. For TimeLens-7B specify --processor pointing to the TimeLens-7B processor for both. The TVG-R1 wrapper caps STA at 64 frames. In the common protocol use 2 fps, video_first, timer1_default and 2,809,856 total pixels for Qwen2.5 or 3,670,016 for Qwen3. OneThinker's main common evaluation allows 2,048 output tokens. See the patch and overlay subdirectories for the rotary-index intervention and InternVL generation.

```sh
python code/generate/released.py TaRO-7B --dataset charades_sta --model MODEL_DIR --n 1000 --out answers.json
python code/timing_check/timing_kappa.py
python code/analysis/panels.py
```

The timing script writes timing_out in the working directory. The panels script draws compact SVG summaries in that directory from the released measurements. It omits the original frame strips. The clock example is STA query 402. Figure CSVs under data/figures include extra runs from the broader experiments. See the table and figure sections above. In data/intervals.csv, origin distinguishes the archived estimates from added intervals. Same-video samples are shared across terms, using 2,000 draws unless specified. The transfer timing samples are stratified by duration. REML and raw or excess SD are different estimands. No sampling bounds are claimed for fixed settings, ranks, split summaries or other statistics without supplied bounds.

## Training from source

Use Linux, four GPUs, the public TimeZero repository at d1a0d54 and its environment including TRL, DeepSpeed, FlashAttention 2 and decord. Set VTG_ROOT to an absolute working directory without spaces. It should contain ext/TimeZero (clean checkout with Charades annotations), models/Qwen2.5-VL-7B-Instruct and datasets/charades_sta/Charades_v1_480. Set PYTHON to the environment's absolute interpreter. Run `bash code/order_training/run.sh`. Preparation patches working copies, draws 2,500 queries using seed 20261125, preprocesses once and enables the GRPO prefix optimization. The training launcher creates ZeRO-3 configurations from the upstream offload configuration. It uses seeds 1–3 for both training and data order, one epoch, batch one per device and gradient accumulation two. SFT uses answer-only loss at 1e-5. GRPO uses eight generations, format and IoU rewards, learning rate 1e-6 and beta 0.04. Evaluate final directories with the common prompt in both orders. The public data include both STA and TL evaluation outputs for every seed.

