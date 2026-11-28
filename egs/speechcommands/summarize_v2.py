"""Summarise QANet-Lite v2 runs: mean +- std test accuracy over seeds.
eval_result.csv rows: [val_acc, val_auc, test_acc, test_auc]."""
import glob, os, re
from collections import defaultdict
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
runs = defaultdict(list)
for f in glob.glob(os.path.join(here, 'exp', 'v2b-*', 'eval_result.csv')):
    name = os.path.basename(os.path.dirname(f))
    key = re.sub(r'-s\d+', '', name)   # group seeds; keeps any -a<alpha>-T<temp> suffix
    runs[key].append(np.loadtxt(f)[2] * 100)

print(f"{'config':<32}{'n':>3}{'test acc (%)':>20}")
for key in sorted(runs):
    a = np.array(runs[key])
    print(f"{key:<32}{len(a):>3}{a.mean():>12.2f} +- {a.std(ddof=1) if len(a) > 1 else 0:.2f}")
