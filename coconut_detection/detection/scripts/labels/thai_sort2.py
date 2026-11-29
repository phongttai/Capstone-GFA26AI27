import pandas as pd, numpy as np
N, T = 1376, 30
p = pd.read_csv("thai_pairs.csv"); f = pd.read_csv("thai_far_matches.csv")
pairs = pd.concat([p[["a", "b", "inliers"]],
                   f.rename(columns={"frame": "a", "best_far": "b"})[["a", "b", "inliers"]]])
pairs[["a", "b"]] = np.sort(pairs[["a", "b"]].values, axis=1)
loc = pd.read_csv("thai_pairs.csv"); loc = loc[loc["shift"].isna() & (loc.inliers > 0)]
loc_keys = set(zip(loc.a, loc.b))
is_loc = pd.Series([(a, b) in loc_keys for a, b in zip(pairs.a, pairs.b)], index=pairs.index)
far = pairs[(pairs.b - pairs.a > 40) & ((pairs.inliers >= T) | (is_loc & (pairs.inliers >= 15)))]
best = far.sort_values("inliers").groupby("b").last()
parent = {int(b): int(r.a) for b, r in best.iterrows()}
for j in range(1101, N + 1):
    parent.setdefault(j, j - 1)
children = {}
for j in sorted(parent): children.setdefault(parent[j], []).append(j)
order, seen = [], set()
def visit(i):
    if i in seen: return
    seen.add(i); order.append(i)
    for c in children.get(i, []): visit(c)
for i in range(1, N + 1):
    if i not in parent: visit(i)
assert sorted(order) == list(range(1, N + 1)), "every frame exactly once"
inl = {int(b): int(r.inliers) for b, r in best.iterrows()}
res = pd.DataFrame({"new_name": [f"img_{k:04d}.jpg" for k in range(1, N + 1)],
                    "original": [f"img_{i:04d}.jpg" for i in order],
                    "pulled_next_to": [f"img_{parent[i]:04d}.jpg" if i in inl else "" for i in order],
                    "inliers": [inl.get(i, "") for i in order]})
res.to_csv("thai_sorted_v2.csv", index=False)
print("pulled up by similarity:", len(inl), "| follow predecessor:", sum(1 for j in range(1101, N + 1) if j not in inl))
print(res.head(14).to_string(index=False))
