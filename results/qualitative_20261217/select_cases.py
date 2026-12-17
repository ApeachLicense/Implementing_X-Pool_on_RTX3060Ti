"""Compare per-query 1K-A ranks: batch 4 (epoch 5) vs GradCache-32 (seed 24, 25; 12 frames).
Inputs: results/checkpoint_analysis_20261109/epoch5/queries.csv and the two saved GradCache-32 score files."""
import csv, json, sys
import numpy as np
b4_csv, s24, s25, out = sys.argv[1:5]
a, b = np.load(s24), np.load(s25)
rows = list(csv.DictReader(open(b4_csv, encoding='utf-8')))
vid = [str(v) for v in a['video_ids']]
assert vid == [r['video_id'] for r in rows] == [str(v) for v in b['video_ids']]
r4 = np.array([int(r['rank']) for r in rows]); ra, rb = a['rank'], b['rank']
fixed = np.where((r4 > 1) & (ra == 1) & (rb == 1))[0]
broken = np.where((r4 == 1) & (ra > 1) & (rb > 1))[0]
summary = {'recall_gradcache32': {'s24': a['recall'].tolist(), 's25': b['recall'].tolist()},
           'batch4_R1': float((r4 == 1).mean() * 100),
           'batch4_miss_gradcache_both_hit': int(len(fixed)),
           'batch4_rank_of_those': {'2-5': int(((r4[fixed] >= 2) & (r4[fixed] <= 5)).sum()),
                                    '6-10': int(((r4[fixed] >= 6) & (r4[fixed] <= 10)).sum()),
                                    '>10': int((r4[fixed] > 10).sum())},
           'batch4_hit_gradcache_both_miss': int(len(broken)),
           'figure_cases': [242, 986, 561, 554, 839]}
with open(out + '/query_comparison.csv', 'w', encoding='utf-8', newline='') as h:
    w = csv.writer(h)
    w.writerow(['query_index', 'video_id', 'caption', 'batch4_rank', 'batch4_top1', 'gc32_s24_rank', 'gc32_s24_top1', 'gc32_s25_rank', 'gc32_s25_top1'])
    for i in range(1000):
        w.writerow([i, vid[i], rows[i]['caption'], r4[i], rows[i]['top1_video_id'], ra[i], vid[a['top1_index'][i]], rb[i], vid[b['top1_index'][i]]])
json.dump(summary, open(out + '/summary.json', 'w'), indent=2)
print(json.dumps(summary))
