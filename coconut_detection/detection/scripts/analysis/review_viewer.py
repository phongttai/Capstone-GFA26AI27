import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402

CHOICES = [
    ("dua_chua_gan", "1 · Dừa chưa gán nhãn"),
    ("khong_phai_dua", "2 · Không phải dừa"),
    ("khong_ro", "3 · Không rõ"),
]

PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm box AAA</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:2}
header b{font-size:15px}#prog{flex:1;color:#555;font-size:14px}
button{font-size:15px;padding:8px 14px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#1f6feb;color:#fff;border-color:#1f6feb}
.help{max-width:1200px;margin:12px auto;padding:0 16px;font-size:14px;line-height:1.5}
.item{max-width:1200px;margin:0 auto 18px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px}
.item.cur{outline:3px solid #f0b400}.pics{display:flex;gap:12px;flex-wrap:wrap}
.pics img{max-height:360px;border-radius:4px}.pics .z{border:1px solid #ccc}
.row{display:flex;gap:8px;margin-top:10px;align-items:center}.id{font-weight:600;margin-right:8px}
</style></head><body>
<header><b>Chấm box trên AAA</b><span id="prog"></span><button onclick="dl()">Tải CSV</button></header>
<div class="help"><b>Câu hỏi duy nhất:</b> cái box <b style="color:#00a3c4">xanh dày</b> có đang ôm đúng <b>một tán cây dừa</b>
mà chưa có khung <b style="color:#b0409c">tím</b> (nhãn) không?<br>
Hình trái = cả khung ảnh (để biết box ở đâu), hình phải = phóng to quanh box. Phím tắt: <b>1</b> dừa chưa gán ·
<b>2</b> không phải dừa (chuối, cây khác, nhà, đất, ảnh nhòe, box lệch/chỉ một phần tán) · <b>3</b> không rõ.
Trả lời được lưu tự động trong trình duyệt; xong thì bấm <b>Tải CSV</b> và gửi file đó.</div>
<div id="list"></div>
<script>
const ITEMS=__ITEMS__, CH=__CHOICES__, KEY="aaa_fp_review_v1";
let ans=JSON.parse(localStorage.getItem(KEY)||"{}"), cur=0;
const list=document.getElementById("list");
ITEMS.forEach((it,i)=>{const d=document.createElement("div");d.className="item";d.id="it"+i;
 d.innerHTML=`<div class="pics"><img src="${it.full}" loading="lazy"><img class="z" src="${it.zoom}" loading="lazy"></div>
 <div class="row"><span class="id">#${it.id}</span>${CH.map(c=>`<button data-v="${c[0]}">${c[1]}</button>`).join("")}</div>`;
 d.querySelectorAll("button").forEach(b=>b.onclick=()=>set(i,b.dataset.v));d.onclick=()=>{cur=i;mark()};list.appendChild(d)});
function set(i,v){ans[ITEMS[i].id]=v;localStorage.setItem(KEY,JSON.stringify(ans));cur=Math.min(i+1,ITEMS.length-1);mark(true)}
function mark(scroll){ITEMS.forEach((it,i)=>{const d=document.getElementById("it"+i);d.classList.toggle("cur",i==cur);
 d.querySelectorAll("button").forEach(b=>b.classList.toggle("on",ans[it.id]==b.dataset.v))});
 document.getElementById("prog").textContent=`Đã chấm ${Object.keys(ans).length}/${ITEMS.length} · đang ở #${ITEMS[cur].id}`;
 if(scroll)document.getElementById("it"+cur).scrollIntoView({behavior:"smooth",block:"center"})}
document.addEventListener("keydown",e=>{const k={"1":0,"2":1,"3":2}[e.key];if(k!==undefined)set(cur,CH[k][0])});
function dl(){const rows=["id,file,x1,y1,x2,y2,verdict"].concat(ITEMS.map(it=>[it.id,it.file,it.x1,it.y1,it.x2,it.y2,ans[it.id]||""].join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\\n")],{type:"text/csv"}));a.download="review_filled.csv";a.click()}
mark();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", required=True)
    ap.add_argument("--gt", default="data/uav_v6/_eval/test.json")
    ap.add_argument("--image_root", default="D:/KLTN/UAV/dataset_v6")
    a = ap.parse_args()
    rv = Path(a.review)
    out = rv.parent / "viewer"
    (out / "img").mkdir(parents=True, exist_ok=True)
    coco = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    path = {Path(im["file_name"]).stem: im for im in coco["images"]}
    gts = {}
    for an in coco["annotations"]:
        gts.setdefault(an["image_id"], []).append(an["bbox"])
    rows = [
        r
        for r in csv.DictReader(
            line for line in open(rv, encoding="utf-8-sig") if not line.startswith("#")
        )
    ]
    items = []
    for r in rows:
        im = path[r["file"]]
        img = cv2.imread(str(Path(a.image_root) / im["file_name"]))
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        zoom = img.copy()
        for gx, gy, gw, gh in gts.get(im["id"], []):
            cv2.rectangle(zoom, (int(gx), int(gy)), (int(gx + gw), int(gy + gh)), (200, 70, 170), 2)
        cv2.rectangle(zoom, (x1, y1), (x2, y2), (230, 200, 0), 4)
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1, cx2, cy2 = (
            max(0, x1 - 2 * bw),
            max(0, y1 - 2 * bh),
            min(w, x2 + 2 * bw),
            min(h, y2 + 2 * bh),
        )
        z = zoom[cy1:cy2, cx1:cx2]
        s = 360 / max(z.shape[:2])
        z = cv2.resize(z, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        full = img.copy()
        cv2.rectangle(full, (x1, y1), (x2, y2), (230, 200, 0), 10)
        cxy, rad = ((x1 + x2) // 2, (y1 + y2) // 2), int(1.6 * max(bw, bh))
        cv2.circle(full, cxy, rad, (0, 200, 255), 8)
        sf = 640 / w
        full = cv2.resize(full, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA)
        n = int(r["id"])
        cv2.imwrite(str(out / "img" / f"{n:03d}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / "img" / f"{n:03d}_zoom.jpg"), z, [cv2.IMWRITE_JPEG_QUALITY, 90])
        items.append(
            {
                "id": n,
                "file": r["file"],
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "full": f"img/{n:03d}_full.jpg",
                "zoom": f"img/{n:03d}_zoom.jpg",
            }
        )
    page = PAGE.replace("__ITEMS__", json.dumps(items)).replace(
        "__CHOICES__", json.dumps(CHOICES, ensure_ascii=False)
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    print(out / "index.html", len(items), "items")


if __name__ == "__main__":
    main()
