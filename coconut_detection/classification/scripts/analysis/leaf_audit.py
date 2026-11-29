import csv, hashlib, collections, re
from pathlib import Path
R=Path('D:/KLTN/Leaf/data_v4/data_v4/data_v4'); V=Path('D:/KLTN/Leaf/dataset_split_v2_2')
import ntpath; nm=ntpath.basename
v22={p.name:(p.parts[-3],p.parts[-2]) for p in V.rglob('*.jpg')}
new={p.name:(p.parts[-3],p.parts[-2]) for p in R.rglob('*.jpg')}
print('v2_2 images',len(v22),'data_v4 images',len(new))
names_audit=set()
for s in ('train','val','test'):
    rows=list(csv.DictReader(open(R/s/'reports'/'relabeling_audit.csv',encoding='utf-8-sig')))
    t=collections.Counter((r['original_folder_label'],r['reviewed_label']) for r in rows)
    print(s,'audit rows',len(rows),dict(t))
    bad=[r for r in rows if r['reviewed_label']!='skip' and new.get(nm(r['source_path']))!=(s,r['reviewed_label'])]
    print('  audit/file mismatch',len(bad),[nm(r['source_path']) for r in bad[:5]])
    names_audit|={nm(r['source_path']) for r in rows}
print('v2_2 not in audit',len(set(v22)-names_audit),'new not in v2_2',len(set(new)-set(v22)))
moved=[n for n in new if n in v22 and v22[n][0]!=new[n][0]]
print('split changed',len(moved),moved[:10])
h=collections.defaultdict(list)
for p in R.rglob('*.jpg'): h[hashlib.md5(p.read_bytes()).hexdigest()].append((p.parts[-3],p.parts[-2],p.name))
d=[v for v in h.values() if len(v)>1]
print('exact dup groups',len(d),'cross-split',sum(len({x[0] for x in v})>1 for v in d),'label-conflict',sum(len({x[1] for x in v})>1 for v in d), d[:5])
print('--- mismatch detail')
for s in ('train','val','test'):
    rows=list(csv.DictReader(open(R/s/'reports'/'relabeling_audit.csv',encoding='utf-8-sig')))
    c=collections.Counter()
    for r in rows:
        n=nm(r['source_path']); f=new.get(n)
        if r['reviewed_label']=='skip':
            c['skip & present' if f else 'skip & absent']+=1; continue
        if f is None: c[f"audit {r['reviewed_label']} -> MISSING"]+=1
        elif f!=(s,r['reviewed_label']): c[f"audit {r['reviewed_label']} -> file {f[1]}"]+=1
    print(s, dict(c))
    fin=collections.Counter(new[n][1] for n in new if new[n][0]==s); print('  files', dict(fin))
