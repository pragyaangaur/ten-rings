"""Compare the independent trajectories with the archived inputs and endpoints."""
import csv
from pathlib import Path
from collections import Counter
from math import isfinite

from recalculate import read


def report():
    with open('verification/direct.csv') as src:
        replay = list(csv.DictReader(src))
    tables = ['thresholds','fields','activation','layers','conductance','convergence','radial','tracks']
    originals = {name:read(name) for name in tables}
    required = {(name, i+1) for name,rows in originals.items() for i in range(len(rows))}
    assert Counter((r['table'],int(r['row'])) for r in replay) == Counter(required)
    quantities = ('time_s','elapsed_s','distance_R','velocity_m_s','delay_s',
                  'force_N','force_over_gravity','stored_J','heat_J','ocean_J','ionosphere_J','drive_term_J')
    summary = []
    for table in tables:
        subset = [r for r in replay if r['table']==table]
        for row in subset:
            orig = originals[table][int(row['row'])-1]
            assert row['event'] == orig.get('event','')
            assert bool(row['delay_s']) == bool(orig.get('delay_s',''))
        for q in quantities:
            nums = []
            for row in subset:
                orig = originals[table][int(row['row'])-1]
                if not orig.get(q):
                    continue
                v,ref = float(row[q]),float(orig[q])
                assert isfinite(v) and isfinite(ref)
                err = abs(v-ref)
                if q in ('delay_s','time_s','elapsed_s'):
                    assert err < 2e-5
                elif q=='velocity_m_s':
                    assert err < .001
                elif q=='distance_R':
                    assert err < 1e-8
                else:
                    assert err <= 5e-6*max(abs(ref),abs(v))
                if q=='delay_s' and ref:
                    assert abs(v/ref-1)<1e-6
                nums.append((err, int(row['row']),err/max(abs(v),abs(ref),1.e-300)))
            if nums:
                worst = max(nums)
                summary.append(dict(table=table,quantity=q,n=len(nums),max_abs=worst[0],
                                    row_max_abs=worst[1],max_rel=max(s[2] for s in nums)))
    with open(Path('verification')/'errors.csv','w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(summary[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)
    print('Checked',len(replay),'rows. All event types agree.')
    for q in ('delay_s','velocity_m_s','distance_R'):
        print(q,'largest absolute difference',max(v['max_abs'] for v in summary if v['quantity']==q))


if __name__ == '__main__':
    report()
