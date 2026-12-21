# Whose Gain Is It? Separating Protocol from Method in Video Temporal Grounding

<a href="https://jinzijie-bupt.github.io/">Zijie Jin</a><sup>1</sup>, Shuai Zhao<sup>1,†</sup>, Haoran Tao<sup>2</sup>, Chaomin Huang<sup>3</sup>

<span><sup>1</sup>Beijing University of Posts and Telecommunications</span> <span><sup>2</sup>University of the Chinese Academy of Sciences</span> <span><sup>3</sup>Peking University</span> <span><sup>†</sup>Corresponding author</span>

[jinzijie@bupt.edu.cn](mailto:jinzijie@bupt.edu.cn) · [zhaoshuaiby@bupt.edu.cn](mailto:zhaoshuaiby@bupt.edu.cn)

[![Homepage](https://img.shields.io/badge/Homepage-Project-1b7034)](https://jinzijie-bupt.github.io/Whose-Gain-Is-It/)
[![arXiv](https://img.shields.io/badge/arXiv-preprint-b31b1b)](https://jinzijie-bupt.github.io/Whose-Gain-Is-It/#abstract)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d)](https://huggingface.co/collections/jinzijie-bupt/whose-gain-is-it-6b292ec7fb5d0fa5a1d0fdca)
[![Hugging Face Data](https://img.shields.io/badge/Hugging%20Face-Data-ffcc4d)](https://huggingface.co/datasets/jinzijie-bupt/Whose-Gain-Is-It)

<p align="center"><img src="docs/static/images/teaser.png" width="540" alt="Without metadata both models fall below a blind span. Presenting the query first inflates the measured gain from 4.8 to 28.8 points."></p>

A shared evaluation protocol can still favor one model. On the first 1,000 Charades-STA queries, switching both models from the method's protocol to the reference changes seven of eleven gains by over ten R@0.5 points. A broken video clock can leave a plausible gain even when both systems score below a blind predictor.

This repository contains parsers, paired scoring, a timing check, prompts, inference adapters, order-training scripts and a paper verifier. The [dataset](https://huggingface.co/datasets/jinzijie-bupt/Whose-Gain-Is-It) holds per-query answers, audit records and intervals. The checkpoint cards report both input orders for each seed.

## Installation

Python 3.11 or newer. The CPU package uses the standard library. Install each generation stack in its own environment.

```sh
git clone https://github.com/jinzijie-bupt/Whose-Gain-Is-It
cd Whose-Gain-Is-It
python -m pip install -e .
python -m pip install -r requirements/cpu.txt
```

## Quick start

```python
from vtg_protocol.parsers import extended
from vtg_protocol.protocols import prompt
from vtg_protocol.scoring import iou
print(prompt("The person opens the door.", "W1"))
print(iou(extended("<answer>2 to 5</answer>"), (2, 6)))  # 0.75
```

```sh
python -m vtg_protocol --parse "<answer>2 to 5</answer>"
vtg-protocol --query "The person opens the door." --template W6
```

To compute a gain with a paired 95% video bootstrap, point `snapshot` to a local dataset copy.

```python
from vtg_protocol.data import Dataset
from vtg_protocol.scoring import paired_bootstrap
ds = Dataset("snapshot")
def load(model):
    return ds.load(model_id=model, run="controlled", benchmark="Charades-STA",
                   template="timer1_default", input_order="video_first", library="vllm011")
print(paired_bootstrap(load("tr1"), load("qwen25")))
```

## Models

Each full fine-tune of Qwen2.5-VL-7B-Instruct occupies about 16 GB. Mixed order is fixed per example. The control learns STAR Interaction answers on full Charades videos.

| Name | Training objective | Input order | Seed |
|---|---|---|---:|
| [whose-gain-qwen7b-sft-vf-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-vf-s1) | SFT | Video first | 1 |
| [whose-gain-qwen7b-sft-vf-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-vf-s2) | SFT | Video first | 2 |
| [whose-gain-qwen7b-sft-vf-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-vf-s3) | SFT | Video first | 3 |
| [whose-gain-qwen7b-sft-qf-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-qf-s1) | SFT | Query first | 1 |
| [whose-gain-qwen7b-sft-qf-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-qf-s2) | SFT | Query first | 2 |
| [whose-gain-qwen7b-sft-qf-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-qf-s3) | SFT | Query first | 3 |
| [whose-gain-qwen7b-sft-mix-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-mix-s1) | SFT | Mixed | 1 |
| [whose-gain-qwen7b-sft-mix-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-mix-s2) | SFT | Mixed | 2 |
| [whose-gain-qwen7b-sft-mix-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sft-mix-s3) | SFT | Mixed | 3 |
| [whose-gain-qwen7b-grpo-vf-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-vf-s1) | GRPO | Video first | 1 |
| [whose-gain-qwen7b-grpo-vf-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-vf-s2) | GRPO | Video first | 2 |
| [whose-gain-qwen7b-grpo-vf-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-vf-s3) | GRPO | Video first | 3 |
| [whose-gain-qwen7b-grpo-qf-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-qf-s1) | GRPO | Query first | 1 |
| [whose-gain-qwen7b-grpo-qf-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-qf-s2) | GRPO | Query first | 2 |
| [whose-gain-qwen7b-grpo-qf-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-qf-s3) | GRPO | Query first | 3 |
| [whose-gain-qwen7b-grpo-mix-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-mix-s1) | GRPO | Mixed | 1 |
| [whose-gain-qwen7b-grpo-mix-s2](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-mix-s2) | GRPO | Mixed | 2 |
| [whose-gain-qwen7b-grpo-mix-s3](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-grpo-mix-s3) | GRPO | Mixed | 3 |
| [whose-gain-qwen7b-sftqa-vf-s1](https://huggingface.co/jinzijie-bupt/whose-gain-qwen7b-sftqa-vf-s1) | SFT on STAR QA (control) | Video first | 1 |

## Reproducing

Use `python -m pip install -r requirements/STACK.txt` for the named stack. The study uses greedy decoding. For inference, obtain the licensed media and annotations separately and set `VTG_DATA_ROOT` to the benchmark root. See [the dataset paths](vtg_protocol/_generation/clock.py) and [protocol notes](REPRODUCTION.md). Supply local model directories. Run each adapter with both checkpoints. Set `--processor` to the TimeLens-7B processor for both runs of that method.

| Step | Command | Software stack |
|---|---|---|
| Parser by wording | `python reproduce/check_numbers.py --data-dir snapshot --analysis parser_wording` | CPU |
| Change in gain | `python reproduce/check_numbers.py --data-dir snapshot --analysis gain_change` | CPU |
| Timing decisions | `python reproduce/check_numbers.py --data-dir snapshot --analysis timing` | CPU |
| Build synthetic clips | `python -m vtg_protocol._canary --src VIDEOS --out CANARY` | video |
| Reference | `python scripts/generate.py --model MODEL --out ref.json --n 1000 --fps 2 --video-meta pass` | vllm011 |
| Fractional clock | `python scripts/generate.py --model MODEL --out clock.json --dataset canary --fps 1.05 --backend hf --rope-fix float` | hf513 |
| Released protocol | `python scripts/generate.py --method TaRO-7B --model MODEL --out own.json --n 1000` | vllm011 |
| Order experiment | `bash configs/order_training/run.sh` | training, Linux and four GPUs |

To train the STAR control, first run the grounding preparation. Put the STAR files `split_file.json`, `STAR_train.json` and `STAR_val.json` in `o3qa/raw/` under `VTG_ROOT`. Then run `bash configs/order_training/o3qa_prepare.sh` and `bash configs/order_training/o3_train.sh sftqa VF 1`. The control uses the same answer-only loss with the correct option text as its target.

For the timing run set `VTG_CANARY_ROOT` to CANARY. The reference pixel budget is 2,809,856 for Qwen2.5 and 3,670,016 for Qwen3 (set `--total-pixels`). The paper's lenient R@0.5 uses `extended`. Timing uses `lenient`. W7–W18 were written after the analysis. Both added analyses write to `added/`.

## Checking the numbers of the paper

```sh
python reproduce/check_numbers.py --download
python reproduce/check_numbers.py --data-dir snapshot
```

The second command works offline. The verifier checks 1,606 printed occurrences. It compares 1,160 numerical results at the displayed precision and labels 446 entries DOCUMENTARY, including settings and contextual claims. Any numerical difference or failed documentary check exits with code 1. See [the recipes](reproduce/numbers.csv).

## Tests

```sh
python -m pip install -e ".[test]"
VTG_SNAPSHOT=snapshot pytest tests
```

The environment variable selects a dataset copy for the cross-check against the research scorer. With no snapshot only the synthetic tests run.

## Repository layout

| Path | Contents |
|---|---|
| `vtg_protocol/` | Parsing, paired scores, timing, protocols, data and generation |
| `reproduce/` | Numerical checks, recipes and analysis scripts |
| `configs/order_training/` | TimeZero patches and launchers for the 18 grounding runs |
| `scripts/` | Inference entry point |
| `requirements/` | Separate software stacks |
| `tests/` | CPU checks |
| `docs/` | Static project page served from main |

## Research code

The [research-code tag](https://github.com/jinzijie-bupt/Whose-Gain-Is-It/tree/research-code/research_code) contains the research scripts and prompts from the release. To use that independent snapshot, run `git worktree add --detach research research-code` and place the dataset's `data/` directory inside `research/research_code/`. Follow the README there. No predictions or weights are tracked here.

## License

Our code and Qwen2.5-VL-7B-Instruct use [Apache-2.0](LICENSE).

| Resource | Upstream terms |
|---|---|
| [Charades](https://prior.allenai.org/projects/charades) / [Charades-STA](https://github.com/jiyanggao/TALL) | Allen Institute for AI noncommercial research license for Charades. Obtain the STA annotations separately. |
| [TimeLens-Bench](https://huggingface.co/datasets/TencentARC/TimeLens-Bench) | See the [TimeLens terms](https://github.com/TencentARC/TimeLens/blob/main/LICENSE) for Tencent material. Check the benchmark card separately for annotation coverage. Source-video rights remain separate. |
| [QVHighlights](https://github.com/jayleicn/moment_detr/tree/main/data) | CC BY-NC-SA 4.0 as reported in the archived benchmark description. Source videos retain their owners' rights. |
| [ActivityNet Captions](https://cs.stanford.edu/people/ranjaykrishna/densevid/) | Follow the annotation provider's terms. The archive lacks a license identifier. Obtain video permissions separately. |
| STAR Interaction | Apache-2.0 for the STAR project. Charades footage retains its research license. |
| Qwen2.5-VL-7B-Instruct and Qwen3-VL-8B-Instruct | Apache-2.0 |
| [TimeZero](https://github.com/www-Ye/TimeZero) | Apache-2.0 for the code. Check checkpoint terms separately. |
| [Time-R1](https://github.com/xiaomi-research/time-r1) | Apache-2.0 for code and the evaluated checkpoint |
| [VideoChat-R1](https://github.com/OpenGVLab/VideoChat-R1) | Apache-2.0 for the evaluated 7B checkpoint |
| MiMo-VL-7B-SFT and MiMo-VL-7B-RL | MIT |
| [TimeLens-8B](https://github.com/TencentARC/TimeLens/blob/main/LICENSE) | Tencent TimeLens terms (BSD-3-Clause with separate dependency notices) |

The following links identify the eleven released checkpoints. The archived evaluations do not include individual license declarations for all of them. Consult the linked revision and its source repository before reuse. No rights to third-party weights, videos or annotations are granted here.

| Method | Upstream model card and license source |
|---|---|
| TVG-R1 | [RuizheChen/TVG-R1](https://huggingface.co/RuizheChen/TVG-R1) |
| TaRO-7B | [zhengmh/TaRO-7B](https://huggingface.co/zhengmh/TaRO-7B) |
| MUSEG-7B | [Darwin-Project/MUSEG-7B](https://huggingface.co/Darwin-Project/MUSEG-7B) |
| VideoChat-R1.5 | [OpenGVLab/VideoChat-R1_5](https://huggingface.co/OpenGVLab/VideoChat-R1_5) |
| EvoGround | [mjjung/EvoGround](https://huggingface.co/mjjung/EvoGround) |
| VideoAuto-R1 | [IVUL-KAUST/VideoAuto-R1-Qwen2.5-VL-7B](https://huggingface.co/IVUL-KAUST/VideoAuto-R1-Qwen2.5-VL-7B) |
| TaRO-8B | [zhengmh/TaRO-8B](https://huggingface.co/zhengmh/TaRO-8B) |
| VideoSSR-8B | [yhx12/VideoSSR](https://huggingface.co/yhx12/VideoSSR) |
| OneThinker-8B | [OneThink/OneThinker-8B](https://huggingface.co/OneThink/OneThinker-8B) |
| TimeLens2-8B | [MCG-NJU/TimeLens2-8B](https://huggingface.co/MCG-NJU/TimeLens2-8B) |
| TimeLens-7B | [TencentARC/TimeLens-7B](https://huggingface.co/TencentARC/TimeLens-7B) |


## Citation

```bibtex
@article{jin2026whose,
  title={Whose Gain Is It? Separating Protocol from Method in Video Temporal Grounding},
  author={Jin, Zijie and Zhao, Shuai and Tao, Haoran and Huang, Chaomin},
  journal={arXiv preprint},
  year={2026}
}
```
