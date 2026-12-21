#!/usr/bin/env python3
"""make_qa_subset.py - O3 control: 2,500 non-grounding video QA examples (STAR Interaction questions) on Charades-STA
train videos, in the annotation format of the O3 grounding subset (make_subset.py) plus an `answers` list.

Per video (same keys as TimeZero's Charades json, so its loader and preprocess_dataset.py accept it):
  {video_id: {duration, timestamps, sentences, answers, qids}}
  sentences[i]  the full user text (question, four options, answer instruction); used verbatim under O3_TEMPLATE=qa
  answers[i]    the supervised assistant turn: "<answer>{correct option text}</answer>"
  timestamps[i] [-1.0, -1.0] placeholder (required by the loaders, unused under O3_TEMPLATE=qa, never shown to the model)
  duration      taken from TimeZero's Charades-STA train.json (the value the grounding runs use)

Selection (seeded):
  pool   = STAR train + val Interaction questions on videos in Charades-STA train (not in Charades-STA test) with a local
           mp4; (video, question) pairs with more than one distinct answer in STAR are dropped (ambiguous once the
           whole video is shown); exact (video, question, answer) repeats are kept once
  videos = every pool video that is also in the O3 grounding subset (their preprocessed tensors are reused)
           + `--new-videos` further pool videos drawn at random (bounded by the preprocessing disk budget)
  round 1 draws one question per video; later rounds draw one more question on randomly chosen videos that still
  have unused questions, until N examples.
Writes: train_<N>.json, eval_tiny.json (first 4 videos; the loader always reads one, eval is off in training),
        prep_new_videos.json (one placeholder entry per video that needs preprocessing), stats.json.
usage: python make_qa_subset.py <star_dir> <tz_train.json> <sta_test.txt> <o3_train.json> <video_dir> <out_dir>
                                [--n 2500] [--new-videos 850] [--seed 20261125] [--tokenizer <model dir>]
"""
import argparse, collections, json, os, random, re, statistics

ap = argparse.ArgumentParser()
for k in ('star_dir', 'tz_train', 'sta_test', 'o3_train', 'video_dir', 'out'):
    ap.add_argument(k)
ap.add_argument('--n', type=int, default=2500)
ap.add_argument('--new-videos', type=int, default=850)
ap.add_argument('--seed', type=int, default=20261125)
ap.add_argument('--tokenizer', default='')
a = ap.parse_args()

INSTR = 'Provide the text of the correct option within the <answer> </answer> tags.'
TIME_WORDS = re.compile(r'\d|\b(seconds?|minutes?|how long|what time|when|timestamps?|start|end|time)\b', re.I)


def user_text(e):
    opts = '\n'.join(f'({"ABCD"[k]}) {c["choice"]}' for k, c in enumerate(e['choices']))
    return f'{e["question"]}\nOptions:\n{opts}\n{INSTR}'


tz = json.load(open(a.tz_train))
sta_test = {l.split()[0] for l in open(a.sta_test) if l.strip()}
o3 = json.load(open(a.o3_train))
star = []
for sp in ('train', 'val'):
    for e in json.load(open(os.path.join(a.star_dir, f'STAR_{sp}.json'))):
        e['split'] = sp
        star.append(e)
n_star = len(star)

pool = [e for e in star if e['question_id'].split('_')[0] == 'Interaction' and e['video_id'] in tz
        and e['video_id'] not in sta_test and os.path.isfile(os.path.join(a.video_dir, e['video_id'] + '.mp4'))]
n_inter = len(pool)
for e in pool:
    ch = [c['choice'] for c in e['choices']]
    assert len(ch) == 4 and len(set(ch)) == 4 and ch.count(e['answer']) == 1, e['question_id']
    assert not TIME_WORDS.search(e['question']), e['question']
answers = collections.defaultdict(set)
for e in pool:
    answers[(e['video_id'], e['question'])].add(e['answer'])
pool = [e for e in pool if len(answers[(e['video_id'], e['question'])]) == 1]
n_unamb = len(pool)
seen, uniq = set(), []
for e in sorted(pool, key=lambda e: e['question_id']):
    k = (e['video_id'], e['question'], e['answer'])
    if k not in seen:
        seen.add(k); uniq.append(e)
pool = uniq

rng = random.Random(a.seed)
by_vid = collections.defaultdict(list)
for e in pool:
    by_vid[e['video_id']].append(e)
reuse = sorted(v for v in by_vid if v in o3)
others = sorted(v for v in by_vid if v not in o3)
new = sorted(rng.sample(others, a.new_videos))
videos = reuse + new
assert len(videos) <= a.n, 'more videos than examples'
left = {v: list(by_vid[v]) for v in videos}
picked = []
for v in videos:
    picked.append(left[v].pop(rng.randrange(len(left[v]))))
while len(picked) < a.n:
    cand = [v for v in videos if left[v]]
    assert cand, 'pool exhausted'
    for v in rng.sample(cand, min(a.n - len(picked), len(cand))):
        picked.append(left[v].pop(rng.randrange(len(left[v]))))
assert len(picked) == a.n and len({e['question_id'] for e in picked}) == a.n

out = {}
for e in sorted(picked, key=lambda e: (e['video_id'], e['question_id'])):
    v = e['video_id']
    r = out.setdefault(v, {'duration': tz[v]['duration'], 'timestamps': [], 'sentences': [], 'answers': [], 'qids': []})
    r['timestamps'].append([-1.0, -1.0]); r['sentences'].append(user_text(e))
    r['answers'].append(f'<answer>{e["answer"]}</answer>'); r['qids'].append(e['question_id'])
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(os.path.join(a.out, f'train_{a.n}.json'), 'w'), indent=0)
json.dump(dict(list(out.items())[:4]), open(os.path.join(a.out, 'eval_tiny.json'), 'w'), indent=0)
prep = {v: {'duration': tz[v]['duration'], 'timestamps': [[-1.0, -1.0]], 'sentences': ['video only']} for v in new}
json.dump(prep, open(os.path.join(a.out, 'prep_new_videos.json'), 'w'))

per_vid = collections.Counter(len(r['sentences']) for r in out.values())
o3_per_vid = collections.Counter(len(r['sentences']) for r in o3.values())
st = {
    'seed': a.seed, 'n': a.n, 'star_questions_train_val': n_star, 'interaction_on_sta_train_local': n_inter,
    'after_ambiguity_filter': n_unamb, 'after_dedup': len(pool), 'pool_videos': len(by_vid),
    'videos_total': len(out), 'videos_shared_with_o3_subset': len(reuse), 'videos_new': len(new),
    'o3_subset_videos': len(o3), 'examples_per_video': sorted(per_vid.items()),
    'o3_examples_per_video': sorted(o3_per_vid.items()),
    'examples_on_shared_videos': sum(1 for e in picked if e['video_id'] in o3),
    'star_split': dict(collections.Counter(e['split'] for e in picked)),
    'interaction_template': dict(collections.Counter(e['question_id'].split('_')[1] for e in picked)),
    'answer_position': dict(collections.Counter('ABCD'[[c['choice'] for c in e['choices']].index(e['answer'])] for e in picked)),
    'distinct_answers': len({e['answer'] for e in picked}),
    'top_answers': collections.Counter(e['answer'] for e in picked).most_common(8),
    'video_duration_mean': round(statistics.mean(r['duration'] for r in out.values()), 2),
    'o3_video_duration_mean': round(statistics.mean(r['duration'] for r in o3.values()), 2),
}
if a.tokenizer:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    L = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
    tpl = ('To accurately pinpoint the event "[EVENT]" in the video, determine the precise time period of the event.\n\n'
           'Provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end '
           'time" within the <answer> </answer> tags. For example: "12.54 to 17.83".')
    qa_u = [L(s) for r in out.values() for s in r['sentences']]
    qa_a = [L(s) for r in out.values() for s in r['answers']]
    g_u, g_a = [], []
    for r in o3.values():
        for (s0, s1), q in zip(r['timestamps'], r['sentences']):
            q = q.strip().lower(); q = q[:-1] if q.endswith('.') else q
            g_u.append(L(tpl.replace('[EVENT]', q))); g_a.append(L(f'<answer>{s0} to {s1}</answer>'))
    m = lambda x: round(statistics.mean(x), 1)
    st['tokens_user_text_mean'] = {'qa': m(qa_u), 'grounding': m(g_u)}
    st['tokens_target_mean_excl_im_end'] = {'qa': m(qa_a), 'grounding': m(g_a)}
json.dump(st, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
print(json.dumps(st))
print(f'wrote {a.n} QA examples over {len(out)} videos ({len(reuse)} shared with the O3 subset, {len(new)} new) -> '
      f'{a.out}/train_{a.n}.json')
