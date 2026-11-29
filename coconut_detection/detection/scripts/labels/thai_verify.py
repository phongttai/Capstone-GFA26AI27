import numpy as np, cv2, csv
from PIL import Image
F=np.load("thai_feats.npy"); n=len(F); S=F@F.T
P=r"D:\KLTN\New folder\New folder\thai_lan\datafull1_2\images\img_%04d.jpg"
sift=cv2.SIFT_create(1200); bf=cv2.BFMatcher()
K,D=[],[]
for k in range(n):
    im=Image.open(P%(k+1)); im.draft("L",(960,540)); g=np.asarray(im.convert("L").resize((960,540)))
    kp,d=sift.detectAndCompute(g,None)
    K.append(np.float32([p.pt for p in kp])); D.append(np.clip(d,0,255).astype(np.uint8))
def inl(a,b):
    m=[x for x,y in bf.knnMatch(D[a].astype(np.float32),D[b].astype(np.float32),k=2) if x.distance<0.75*y.distance]
    if len(m)<8: return 0
    H,mk=cv2.findHomography(K[a][[x.queryIdx for x in m]],K[b][[x.trainIdx for x in m]],cv2.RANSAC,4.0)
    return int(mk.sum()) if mk is not None else 0
far=S.copy()
for i in range(n): far[i,max(0,i-40):i+41]=-1
rows=[]
adj=[inl(i,i+1) for i in range(n-1)]
for i in range(n):
    cand=np.argsort(-far[i])[:8]
    res=sorted(((inl(i,j),j) for j in cand), reverse=True)[0]
    rows.append((i+1,res[1]+1,res[0],round(float(S[i,res[1]]),3), adj[i] if i<n-1 else ""))
    if i%200==0: print(i,flush=True)
csv.writer(open("thai_far_matches.csv","w",newline="")).writerows([("frame","best_far","inliers","emb_sim","inliers_next")]+rows)
