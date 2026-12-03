import base64
import threading
import time

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, request
from ultralytics import YOLO
from pathlib import Path
from src.vehicle_detection.vehicle_plate_pipeline import (
    detect_plates, detect_vehicles, link_vehicle,
    PLATE_MODEL_PATH, VEHICLE_MODEL_PATH)
from src.ocr.crnn import CRNN, predict
from src.alpr.run_alpr import validate, put_label, OCR_MODEL, DEV, CROP_PAD
from src.preprocessing.enhance_images import enhance_image
from src.plate_processing.plate_preprocess import preprocess_plate
import os
import tempfile
from collections import defaultdict
MAX_SIDE = 2500          # larger uploads are shrunk for speed
ROOT = Path(__file__).resolve().parents[2]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
lock = threading.Lock()

print("Loading models...")
plate_model = YOLO(str(PLATE_MODEL_PATH))
vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))
ocr = CRNN().to(DEV)
ocr.load_state_dict(torch.load(OCR_MODEL, map_location=DEV))
ocr.eval()
print("Ready.")


def b64(img, q=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()

def merge_plates(plates):
    """Merge plate boxes that overlap by more than 15% of the smaller one."""
    boxes = [list(p) for p in plates]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw <= 0 or ih <= 0:
                    continue
                small = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
                if iw * ih > 0.15 * small:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]),
                                max(a[4], b[4])] + a[5:]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes

def process(img):
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    enh = enhance_image(img)
    out = img.copy()
    plates = merge_plates(detect_plates(plate_model, enh))
    vehicles = detect_vehicles(vehicle_model, img)

    results, linked = [], set()
    for pl in plates:
        x1, y1 = max(0, int(pl[0])), max(0, int(pl[1]))
        x2, y2 = min(w, int(pl[2])), min(h, int(pl[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        bw, bh = x2 - x1, y2 - y1
        if pl[4] < 0.5 or bw < 40 or not (1.8 <= bw / bh <= 6.5):
            continue          
        # weak detection, too small, or not plate-shaped
        px, py = int((x2 - x1) * CROP_PAD), int((y2 - y1) * CROP_PAD)
        crop = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        raw, oc = predict(ocr, crop, DEV)
        pre, angle = preprocess_plate(crop, return_angle=True)
        ok, shown = validate(raw)
        v = link_vehicle(pl, vehicles)
        vehicle = None
        if v is not None:
            linked.add(v)
            vehicle = str(vehicles[v][4])

        color = (0, 255, 0) if ok else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        put_label(out, shown if ok else f"? {raw}", x1, y1, color)
        results.append({
            "text": shown if ok else (raw or "(unreadable)"),
            "valid": ok,
            "vehicle": vehicle,
            "det_conf": round(float(pl[4]), 2),
            "ocr_conf": round(float(oc), 2),
            "crop": b64(crop),
            "pre": b64(pre),
            "angle": round(float(angle)),
        })

    for v in linked:
        vx1, vy1, vx2, vy2, _ = vehicles[v]
        cv2.rectangle(out, (int(vx1), int(vy1)), (int(vx2), int(vy2)), (255, 150, 0), 2)
    return out, results, enh
import traceback
from werkzeug.exceptions import HTTPException


@app.errorhandler(Exception)
def on_error(e):
    traceback.print_exc()
    code = e.code if isinstance(e, HTTPException) else 500
    return jsonify(error=f"{type(e).__name__}: {e}"), code
@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.post("/api/read")
def api_read():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="Could not read this file as an image"), 400
    t = time.time()
    with lock:
        out, plates, enh = process(img)
    return jsonify(image=b64(out), enhanced=b64(enh), plates=plates,
                   seconds=round(time.time() - t, 1))

MAX_FRAMES = 30          # frames analysed per video (spread over the whole video)
VIDEO_MAX_SIDE = 1600    # frames are shrunk to this size for speed


def analyze(img):
    """Detect and read every plate in one frame (no drawing)."""
    h, w = img.shape[:2]
    enh = enhance_image(img)
    plates = merge_plates(detect_plates(plate_model, enh))
    vehicles = detect_vehicles(vehicle_model, img)
    out = []
    for pl in plates:
        x1, y1 = max(0, int(pl[0])), max(0, int(pl[1]))
        x2, y2 = min(w, int(pl[2])), min(h, int(pl[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        px, py = int((x2 - x1) * CROP_PAD), int((y2 - y1) * CROP_PAD)
        crop = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        raw, oc = predict(ocr, crop, DEV)
        ok, shown = validate(raw, oc)
        v = link_vehicle(pl, vehicles)
        out.append({
            "box": (x1, y1, x2, y2),
            "text": shown if ok else (raw or ""),
            "valid": ok,
            "conf": float(oc),
            "vehicle": str(vehicles[v][4]) if v is not None else None,
            "crop": crop,
        })
    return out


def build_tracks(frames_dets, frame_w):
    """Link detections of the same plate across sampled frames (nearest centre)."""
    tracks = []
    max_dist = 0.2 * frame_w
    for dets in frames_dets:
        used = set()
        for d in dets:
            b = d["box"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            best, bd = None, max_dist
            for ti, t in enumerate(tracks):
                if ti in used:
                    continue
                dist = ((cx - t["cx"]) ** 2 + (cy - t["cy"]) ** 2) ** 0.5
                if dist < bd:
                    best, bd = ti, dist
            if best is None:
                tracks.append({"cx": cx, "cy": cy, "dets": [d]})
                used.add(len(tracks) - 1)
            else:
                t = tracks[best]
                t["dets"].append(d)
                t["cx"], t["cy"] = cx, cy
                used.add(best)
    return tracks


def summarize(track):
    """Majority vote (weighted by OCR confidence) over one plate's readings."""
    dets = track["dets"]
    pool = [d for d in dets if d["valid"]] or dets
    score = defaultdict(float)
    for d in pool:
        score[d["text"]] += d["conf"]
    text = max(score, key=score.get)
    same = [d for d in pool if d["text"] == text]
    best = max(same, key=lambda d: d["conf"])
    return {"text": text, "valid": best["valid"], "votes": len(same),
            "seen": len(dets), "conf": sum(d["conf"] for d in same) / len(same),
            "vehicle": best["vehicle"], "time": best["t"], "crop": best["crop"]}


@app.post("/api/video")
def api_video():
    f = request.files.get("video")
    if f is None:
        return jsonify(error="No video uploaded"), 400
    suffix = os.path.splitext(f.filename or "")[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    f.save(tmp.name)
    t0 = time.time()
    cap = None
    try:
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            return jsonify(error="Could not open this video file"), 400
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * 0.5)))              # one frame every 0.5 s
        if total and total / step > MAX_FRAMES:
            step = max(1, total // MAX_FRAMES)             # spread over the whole video

        frames_dets, idx, width = [], 0, 0
        with lock:
            while len(frames_dets) < MAX_FRAMES:
                if not cap.grab():
                    break
                if idx % step == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        h, w = frame.shape[:2]
                        if max(h, w) > VIDEO_MAX_SIDE:
                            s = VIDEO_MAX_SIDE / max(h, w)
                            frame = cv2.resize(frame, (int(w * s), int(h * s)),
                                               interpolation=cv2.INTER_AREA)
                        width = frame.shape[1]
                        dets = analyze(frame)
                        for d in dets:
                            d["t"] = round(idx / fps, 1)
                        frames_dets.append(dets)
                idx += 1
    finally:
        if cap is not None:
            cap.release()
        try:
            os.remove(tmp.name)
        except OSError:
            pass

        tracks = build_tracks(frames_dets, width or 1)
    save_dir = ROOT / "runs/video_crops"
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = os.path.splitext(f.filename or "video")[0][:20]
    for ti, t in enumerate(tracks):                      # keep crops for labeling later
        for k, d in enumerate(t["dets"]):
            cv2.imwrite(str(save_dir / f"{stem}_t{ti}_{k}.jpg"), d["crop"])
    summaries = [summarize(t) for t in tracks]
    # keep a plate only if valid AND the same reading appeared in at least 2 frames
    summaries = [s for s in summaries if s["valid"] and s["votes"] >= 2]
    # the same final text from two tracks = the same plate: keep the stronger one
    merged = {}
    for s in summaries:
        key = s["text"] if s["valid"] else id(s)
        if key not in merged or s["votes"] > merged[key]["votes"]:
            merged[key] = s
    result = sorted(merged.values(), key=lambda s: -s["votes"])
    for s in result:
        s["crop"] = b64(s["crop"])
        s["conf"] = round(s["conf"], 2)
    return jsonify(tracks=result, frames=len(frames_dets),
                   seconds=round(time.time() - t0, 1))

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tunisian plate recognition</title>
<style>
:root{--bg:#f4f6f9;--card:#fff;--text:#1c1f24;--muted:#6b7280;--accent:#2563eb;--ok:#16a34a;--warn:#d97706;--line:#d9dde3}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#1a1d23;--text:#e8eaed;--muted:#9aa0a6;--accent:#60a5fa;--ok:#4ade80;--warn:#fbbf24;--line:#2d323b}}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--text)}
header{padding:28px 16px 8px;text-align:center}
h1{font-size:1.6rem;margin:0 0 6px}
p.sub{color:var(--muted);margin:0 auto;max-width:620px}
main{max-width:920px;margin:0 auto;padding:16px}
#drop{border:2px dashed var(--line);background:var(--card);border-radius:14px;padding:40px 16px;text-align:center;cursor:pointer;transition:.15s}
#drop:hover,#drop.over{border-color:var(--accent)}
#drop b{color:var(--accent)}
#drop small{display:block;color:var(--muted);margin-top:6px}
#status{margin:16px 0;color:var(--muted);display:flex;align-items:center;gap:10px;min-height:24px}
.spin{width:18px;height:18px;border:3px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:s .8s linear infinite}
@keyframes s{to{transform:rotate(360deg)}}
img.full{max-width:100%;border-radius:12px;border:1px solid var(--line);display:block}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
button,a.btn{font:inherit;font-size:.85rem;padding:7px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--text);cursor:pointer;text-decoration:none}
button:hover,a.btn:hover{border-color:var(--accent);color:var(--accent)}
.card{display:flex;gap:16px;align-items:center;flex-wrap:wrap;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-top:12px}
.card img{height:64px;max-width:220px;border-radius:6px;border:1px solid var(--line)}
.plate{display:flex;align-items:center;gap:14px;background:#111;color:#fff;border:3px solid #ddd;border-radius:8px;padding:6px 18px;font-size:1.9rem;font-weight:700;letter-spacing:.06em;font-family:"Arial Black",Arial,sans-serif}
.plate .ar{font-size:1.3rem;font-weight:400;letter-spacing:0}
.plate.bad{color:var(--warn);border-color:var(--warn)}
.info{flex:1;min-width:200px}
.tag{display:inline-block;background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:.78rem;color:var(--muted);margin:6px 6px 0 0}
.tag.ok{color:var(--ok)}.tag.warn{color:var(--warn)}
h2{font-size:1.05rem;margin:28px 0 4px}
table{width:100%;border-collapse:collapse;font-size:.85rem;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}
.note{color:var(--muted);font-size:.8rem;margin:24px 0}
.cap{font-size:.72rem;color:var(--muted);margin-bottom:3px}

</style></head><body>
<header>
<h1>Tunisian plate recognition</h1>
<p class="sub">Upload a photo of a vehicle. The system detects the vehicle and its plate, then reads the number.</p>
</header>
<main>
<div id="drop"><b>Click to choose</b>,drag an image or a video here, or paste one with Ctrl+V<small>JPG, PNG, WEBP up to 15 MB</small></div>
<input id="file" type="file" accept="image/*,video/*" hidden>
<div id="status"></div>
<div id="out"></div>
<div id="hist"></div>
<p class="note">Results are automatic estimates . Small, blurry, rotated or two-row plates can be misread, so check important results by eye.</p>
</main>
<script>
var drop=document.getElementById('drop'),fileIn=document.getElementById('file'),
    out=document.getElementById('out'),stat=document.getElementById('status'),
    hist=document.getElementById('hist'),rows=[];
drop.onclick=function(){fileIn.click()};
drop.ondragover=function(e){e.preventDefault();drop.classList.add('over')};
drop.ondragleave=function(){drop.classList.remove('over')};
drop.ondrop=function(e){e.preventDefault();drop.classList.remove('over');
  if(e.dataTransfer.files[0])send(e.dataTransfer.files[0])};
fileIn.onchange=function(){if(fileIn.files[0])send(fileIn.files[0]);fileIn.value=''};
document.addEventListener('paste',function(e){
  var f=e.clipboardData&&e.clipboardData.files[0];if(f)send(f)});
function esc(s){return String(s).replace(/[&<>]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c]})}
function plateHTML(p){
  if(p.valid&&p.text.indexOf(' - ')<0){
    return '<div class="plate"><span>'+esc(p.text.replace(' (N.T)',''))+'</span><span class="ar">&#1606;.&#1578;</span></div>'}
        if(p.valid){var t=p.text.split(' - ');
    return '<div class="plate"><span>'+esc(t[0])+'</span><span class="ar">&#1578;&#1608;&#1606;&#1587;</span><span>'+esc(t[1])+'</span></div>'}
  return '<div class="plate bad"><span>'+esc(p.text)+'</span></div>';
}
function copyText(t,btn){navigator.clipboard.writeText(t).then(function(){
  var o=btn.textContent;btn.textContent='Copied';setTimeout(function(){btn.textContent=o},1200)})}
async function send(f){
  if(f.type&&f.type.indexOf('video/')===0){return sendVideo(f)}
  stat.innerHTML='<div class="spin"></div><span>Processing...</span>';out.innerHTML='';
  var fd=new FormData();fd.append('image',f);
  try{
    var r=await fetch('/api/read',{method:'POST',body:fd});
    var d=await r.json();
    if(!r.ok){stat.textContent=d.error||'Error';return}
    stat.textContent=d.plates.length?(d.plates.length+' plate(s) found in '+d.seconds+' s'):'No plate found in this image';
       var h='<div class="cap">1. Enhanced image (CLAHE, denoise, sharpen), used for plate detection</div>'
      +'<img class="full" src="'+d.enhanced+'">'
      +'<div class="cap" style="margin-top:12px">2. Detection: vehicle (orange) and plate (green/orange)</div>'
      +'<img class="full" src="'+d.image+'">'
      +'<div class="bar"><a class="btn" download="result.jpg" href="'+d.image+'">Download annotated image</a></div>';
    d.plates.forEach(function(p,i){
      h+='<div class="card"><div><div class="cap">3. plate crop</div><img src="'+p.crop+'"></div>'
        +'<div><div class="cap">4. preprocessed (deskew '+p.angle+'&deg;)</div><img src="'+p.pre+'"></div>'
        +'<div class="info"><div class="cap">5. OCR + validation</div>'+plateHTML(p)
        +'<span class="tag '+(p.valid?'ok':'warn')+'">'+(p.valid?'valid format':'format not valid, check manually')+'</span>'
        +(p.vehicle?'<span class="tag">vehicle: '+esc(p.vehicle)+'</span>':'')
        +'<span class="tag">detection '+p.det_conf+'</span><span class="tag">OCR '+p.ocr_conf+'</span></div>'
        +'<button data-i="'+i+'">Copy</button></div>';
      rows.push([f.name||'pasted',p.text,p.valid,p.vehicle||'',p.det_conf,p.ocr_conf]);
    
    });
    out.innerHTML=h;
    out.querySelectorAll('button[data-i]').forEach(function(b){
      b.onclick=function(){copyText(d.plates[b.dataset.i].text,b)}});
    renderHist();
  }catch(e){stat.textContent='Request failed: '+e}
}
async function sendVideo(f){
  stat.innerHTML='<div class="spin"></div><span>Analyzing video, this can take 1 to 2 minutes...</span>';out.innerHTML='';
  var fd=new FormData();fd.append('video',f);
  try{
    var r=await fetch('/api/video',{method:'POST',body:fd});
    var d=await r.json();
    if(!r.ok){stat.textContent=d.error||'Error';return}
    stat.textContent=d.tracks.length?(d.tracks.length+' plate(s) found, '+d.frames+' frames analyzed in '+d.seconds+' s'):'No plate found in this video';
    var h='';
    d.tracks.forEach(function(p,i){
      h+='<div class="card"><div><div class="cap">best frame (at '+p.time+' s)</div><img src="'+p.crop+'"></div>'
        +'<div class="info"><div class="cap">final reading = majority vote over the video</div>'+plateHTML(p)
        +'<span class="tag '+(p.valid?'ok':'warn')+'">'+(p.valid?'valid format':'format not valid, check manually')+'</span>'
        +(p.vehicle?'<span class="tag">vehicle: '+esc(p.vehicle)+'</span>':'')
        +'<span class="tag">same reading in '+p.votes+' of '+p.seen+' frames</span>'
        +'<span class="tag">OCR '+p.conf+'</span></div>'
        +'<button data-i="'+i+'">Copy</button></div>';
      rows.push([f.name||'video',p.text,p.valid,p.vehicle||'','video',p.conf]);
    });
    out.innerHTML=h;
    out.querySelectorAll('button[data-i]').forEach(function(b){
      b.onclick=function(){copyText(d.tracks[b.dataset.i].text,b)}});
    renderHist();
  }catch(e){stat.textContent='Request failed: '+e}
}
function renderHist(){
  if(!rows.length){hist.innerHTML='';return}
  var h='<h2>Session history</h2><div class="bar"><button id="csv">Export CSV</button><button id="clr">Clear</button></div>'
    +'<table><tr><th>Image</th><th>Plate</th><th>Valid</th><th>Vehicle</th><th>Det.</th><th>OCR</th></tr>';
  rows.slice().reverse().forEach(function(r){
    h+='<tr><td>'+esc(r[0])+'</td><td>'+esc(r[1])+'</td><td>'+(r[2]?'yes':'no')+'</td><td>'+esc(r[3])+'</td><td>'+r[4]+'</td><td>'+r[5]+'</td></tr>'});
  hist.innerHTML=h+'</table>';
  document.getElementById('clr').onclick=function(){rows=[];renderHist()};
  document.getElementById('csv').onclick=function(){
    var nl=String.fromCharCode(10);
    var txt='image,plate,valid,vehicle,det_conf,ocr_conf'+nl+rows.map(function(r){
      return r.map(function(x){return '"'+String(x).split('"').join('""')+'"'}).join(',')}).join(nl);
    var a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([txt],{type:'text/csv'}));
    a.download='plates.csv';a.click()};
}
</script></body></html>
"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)