import numpy as np, cv2, csv, hashlib, glob, os, pandas as pd
from collections import defaultdict
from PIL import Image
P=r"D:\KLTN\New folder\New folder\thai_lan\datafull1_2\images\img_%04d.jpg"; n=1376
hs=defaultdict(list)
for k in range(1,n+1): hs[hashlib.md5(open(P%k,'rb').read()).hexdigest()].append(k)
print("exact duplicate sets:",[v for v in hs.values() if len(v)>1])
F=np.load("thai_feats.npy"); S=F@F.T
d=pd.read_csv("thai_far_matches.csv")
pairs={(i,i+1) for i in range(1,n)} | {(i,i+2) for i in range(1,n-1)}
pairs|={tuple(sorted((r.frame,r.best_far))) for r in d[d.inliers>=30].itertuples()}
for i in range(n):
    for j in np.argsort(-S[i])[1:4]: pairs.add(tuple(sorted((i+1,int(j)+1))))
sift=cv2.SIFT_create(1200); bf=cv2.BFMatcher(); cache={}
def feat(k):
    if k not in cache:
        im=Image.open(P%k); im.draft("L",(960,540)); g=np.asarray(im.convert("L").resize((960,540)))
        kp,de=sift.detectAndCompute(g,None); cache[k]=(np.float32([p.pt for p in kp]),de,g)
    return cache[k]
rows=[]
for a,b in sorted(pairs):
    ka,da,ga=feat(a); kb,db,gb=feat(b)
    m=[x for x,y in bf.knnMatch(da,db,k=2) if x.distance<0.75*y.distance]
    if len(m)<8: rows.append((a,b,0,"","","")); continue
    H,mk=cv2.findHomography(ka[[x.queryIdx for x in m]],kb[[x.trainIdx for x in m]],cv2.RANSAC,4.0)
    if H is None: rows.append((a,b,0,"","","")); continue
    c=cv2.perspectiveTransform(np.float32([[480,270]]).reshape(-1,1,2),H).ravel()
    shift=float(np.hypot(c[0]-480,c[1]-270))/960
    sc=float(np.sqrt(abs(np.linalg.det(H[:2,:2]))))
    diff=float(np.abs(cv2.resize(ga,(240,135)).astype(int)-cv2.resize(gb,(240,135)).astype(int)).mean())
    rows.append((a,b,int(mk.sum()),round(shift,3),round(sc,3),round(diff,1)))
pd.DataFrame(rows,columns=["a","b","inliers","shift","scale","pixdiff"]).to_csv("thai_pairs.csv",index=False)
print("pairs",len(rows))
