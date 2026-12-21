#!/usr/bin/env python3
"""patch_tz.py - O3 controlled order experiment: minimal, asserted edits to a working copy of TimeZero (d1a0d54).

Environment switches read at run time (defaults reproduce the original code):
  O3_ORDER     = orig | VF | QF | MIX   prompt order in training (orig: TimeZero's own, text before video)
                                         MIX: text first iff md5(video_id + query) is odd, fixed per sample
  O3_TEMPLATE  = orig | answer          GRPO: 'answer' uses TimeZero's SFT question (answer tag only, no <think>)
                                         and a format reward that checks <answer>...</answer> only
Touches: src/open_r1/trainer/grpo_trainer_video.py, src/open_r1/grpo_video.py, src/open_r1/sft.py.
usage: python patch_tz.py <TimeZero working copy> [--qa]

--qa (O3 non-grounding control, SFT only) additionally applies three asserted edits to sft.py, all inactive unless
  O3_TEMPLATE=qa. Under O3_TEMPLATE=qa the loader keeps the data's `sentences` entry verbatim as the user text (no
  lowercasing, no grounding template) and takes the assistant turn from the data's parallel `answers` list
  (make_qa_subset.py). Without --qa the patched code is byte-identical to the copy used for the VF/QF/MIX runs.
"""
import sys, os

HELPER = '''
import hashlib as _o3_hashlib, os as _o3_os
O3_ANSWER_TEMPLATE = """To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.

Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83"."""


def o3_text_first(example, default_text_first=True):
    order = _o3_os.environ.get("O3_ORDER", "orig")
    if order == "VF":
        return False
    if order == "QF":
        return True
    if order == "MIX":
        key = _o3_os.path.basename(str(example["video_path"])) + "|" + str(example["problem"])
        return int(_o3_hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 1
    return default_text_first


def o3_content(example, text, video):
    return [text, video] if o3_text_first(example) else [video, text]
'''


def edit(path, old, new, count=1):
    s = open(path, encoding='utf-8').read()
    n = s.count(old)
    assert n == count, f'{path}: expected {count} match(es), found {n}:\n{old[:200]}'
    s = s.replace(old, new)
    open(path, 'w', encoding='utf-8').write(s)


def redit(path, pattern, new):
    """Regex edit, whitespace-tolerant: every run of whitespace in `pattern` (a literal) matches \\s*."""
    import re
    s = open(path, encoding='utf-8').read()
    rx = r'\s*'.join(re.escape(tok) for tok in pattern.split())
    hits = list(re.finditer(rx, s))
    assert len(hits) == 1, f'{path}: expected 1 match, found {len(hits)}:\n{pattern[:200]}'
    m = hits[0]
    s = s[:m.start()] + new.lstrip() + s[m.end():]  # the match starts after the original indentation
    open(path, 'w', encoding='utf-8').write(s)


def main(root):
    tr = os.path.join(root, 'src/open_r1/trainer/grpo_trainer_video.py')
    gv = os.path.join(root, 'src/open_r1/grpo_video.py')
    sf = os.path.join(root, 'src/open_r1/sft.py')
    for p in (tr, gv, sf):
        assert 'o3_text_first' not in open(p, encoding='utf-8').read(), f'{p} already patched'

    # GRPO trainer: order + template
    edit(tr, 'QUESTION_TEMPLATE = """', HELPER + '\nQUESTION_TEMPLATE = """')
    redit(tr, '''        return [
                # {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                        {"type": "text", "text": QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])},
                        {"type": "video",
                        "video": example["video_path"],
                        "total_pixels": 3584 * 28 * 28,
                        "min_pixels": 16 * 28 * 28,
                        },
                    ]
                },
            ]''', '''        tpl = O3_ANSWER_TEMPLATE if _o3_os.environ.get("O3_TEMPLATE", "orig") == "answer" else QUESTION_TEMPLATE
        text = {"type": "text", "text": tpl.replace("[EVENT]", example["problem"])}
        video = {"type": "video", "video": example["video_path"], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 * 28}
        return [{"role": "user", "content": o3_content(example, text, video)}]''')

    # GRPO script: format reward follows the template
    edit(gv, '''    pattern = re.compile(r'<think>.*?</think>\\s*<answer>.*?</answer>', re.DOTALL)''',
         '''    if os.environ.get("O3_TEMPLATE", "orig") == "answer":
        pattern = re.compile(r'<answer>.*?</answer>', re.DOTALL)
    else:
        pattern = re.compile(r'<think>.*?</think>\\s*<answer>.*?</answer>', re.DOTALL)''')

    # SFT: order (its template is already answer-only)
    edit(sf, 'QUESTION_TEMPLATE = """', HELPER + '\nQUESTION_TEMPLATE = """')
    redit(sf, '''        "content": [
            {"type": "text", "text": QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])},
            {"type": "video",
            "video": example["video_path"],
            "total_pixels": 3584 * 28 * 28,
            "min_pixels": 16 * 28 * 28,
            },
            ]
    })''', '''        "content": o3_content(example,
            {"type": "text", "text": QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])},
            {"type": "video", "video": example["video_path"], "total_pixels": 3584 * 28 * 28, "min_pixels": 16 * 28 * 28}),
    })''')
    # SFT: optional answer-only loss (TimeZero's collate_fn trains on every non-pad, non-video token, prompt included)
    edit(sf, '''    labels[labels == video_token_id] = -100
    batch["labels"] = labels''', '''    labels[labels == video_token_id] = -100
    if _o3_os.environ.get("O3_SFT_LOSS", "orig") == "answer":
        # turns: [system, user, assistant(answer), assistant(generation prompt appended by the template)]
        ids = batch["input_ids"][0]
        im_start = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        pos = (ids == im_start).nonzero().flatten().tolist()
        assert len(pos) >= 3, pos
        a0 = pos[-2] + 3  # skip '<|im_start|>', 'assistant', '\\n'
        labels[0, :a0] = -100
        labels[0, pos[-1]:] = -100
        global _O3_SHOWN
        if not globals().get("_O3_SHOWN"):
            _O3_SHOWN = True
            print("[o3] supervised tokens:", repr(processor.tokenizer.decode(ids[labels[0] != -100])), flush=True)
    batch["labels"] = labels''')
    print('patched', root)


QA_HELPER = '''

def o3_qa():
    """O3 control (O3_TEMPLATE=qa): user text and assistant answer are taken verbatim from the data."""
    return _o3_os.environ.get("O3_TEMPLATE", "orig") == "qa"
'''


def main_qa(root):
    """Additive edits for the non-grounding control; run after main() on the same copy."""
    sf = os.path.join(root, 'src/open_r1/sft.py')
    s = open(sf, encoding='utf-8').read()
    assert 'o3_text_first' in s and 'def o3_qa' not in s, f'{sf}: needs the O3 patch and must not have the qa patch'
    edit(sf, '\nQUESTION_TEMPLATE = """', QA_HELPER + '\nQUESTION_TEMPLATE = """')
    # loader: keep the user text verbatim and carry the answer
    edit(sf, '''                if preprocessed_data_path != "": # If preprocessed data path is provided, construct the path''',
         '''                if o3_qa():
                    assert len(video_data["answers"]) == len(video_data["sentences"]), video_id
                    example["problem"] = video_data["sentences"][sentence_id]
                    example["answer"] = video_data["answers"][sentence_id]
                if preprocessed_data_path != "": # If preprocessed data path is provided, construct the path''')
    # user turn: no grounding template
    edit(sf, '''"text": QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])}''',
         '''"text": example["problem"] if o3_qa() else QUESTION_TEMPLATE.replace("[EVENT]", example["problem"])}''')
    # assistant turn: the answer string from the data
    edit(sf, '''    st, ed = example["solution"]
    answer_text = f"<answer>{str(st)} to {str(ed)}</answer>"''', '''    if o3_qa():
        answer_text = example["answer"]
    else:
        st, ed = example["solution"]
        answer_text = f"<answer>{str(st)} to {str(ed)}</answer>"''')
    print('patched (qa)', root)


if __name__ == '__main__':
    main(sys.argv[1])
    if '--qa' in sys.argv[2:]:
        main_qa(sys.argv[1])
