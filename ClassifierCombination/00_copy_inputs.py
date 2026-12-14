"""Copy the inputs this folder needs from ../Smoothness/data, so ClassifierCombination stands alone.

    data/rps.csv               every RP of the floor: rp, x, y                        (from Smoothness 03)
    data/floor_meta.json       APs, AP -> MAC, known AP positions, metric units       (from Smoothness 03)

    ../venv/bin/python 00_copy_inputs.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'Smoothness' / 'data'
DST = HERE / 'data'

if __name__ == '__main__':
    DST.mkdir(exist_ok=True)
    shutil.copyfile(SRC / 'rps.csv', DST / 'rps.csv')
    meta = json.loads((SRC / 'graph_meta.json').read_text())
    keep = {k: meta[k] for k in ('aps', 'ap_mac', 'ap_coords', 'metric_unit', 'radius_m')}
    keep['metric_unit'] = {**keep['metric_unit'], 'RTT_SD': 'm'}
    (DST / 'floor_meta.json').write_text(json.dumps(keep, indent=2))
    print('copied rps.csv and floor_meta.json')
