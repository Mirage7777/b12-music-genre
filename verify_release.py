"""Check this package and compare a new inference export with the saved answers."""
import argparse,csv,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def same(p1,p2,id_key):
    def rows(path):
        with path.open(encoding='utf-8-sig',newline='') as fp:
            r=list(csv.DictReader(fp))
        keyed={a[id_key]:a for a in r}
        assert len(r)==len(keyed)
        return keyed
    a,b=rows(p1),rows(p2)
    if id_key=='track_id':
        # Original inference emits track IDs. Resolve the separate artist field from the split.
        with (HERE/'data/split.csv').open(encoding='utf8') as stream:
            artist={r['track_id']:r['artist_id'] for r in csv.DictReader(stream) if r['split']=='test'}
        assert artist.keys()==a.keys()
        for k,item in a.items():item.setdefault('artist_id',artist[k])
    assert a==b,f'Different answers in {p1}'
    print('Identical rows',len(a),p1.name)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arc',type=Path,help='Path to arc_run/predictions.csv')
    p.add_argument('--original',type=Path,help='Path to replayed_original.csv')
    arg=p.parse_args()
    hashes=(HERE/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for line in hashes:
        expected,rel=line.split('  ',1)
        data=(HERE/rel).read_bytes()
        assert hashlib.sha256(data).hexdigest()==expected,rel
    print('Package verified',len(hashes),'files')
    if arg.arc:same(arg.arc,HERE/'data/arc.csv','id')
    if arg.original:same(arg.original,HERE/'data/original_test.csv','track_id')
