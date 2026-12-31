"""Package the full-frame ClickHouse APNGs for offline, frame-by-frame review."""
import base64
import csv
import json
from pathlib import Path
import struct
import zlib


def frames(name):
    # Rewrap the original compressed scanlines. No decoding or resampling.
    png = Path(name).read_bytes()
    pos = 8
    out = []
    while pos < len(png):
        n, kind = struct.unpack_from(">I4s", png, pos)
        if kind == b"fcTL":
            out.append(png[:33])
        elif kind in (b"IDAT", b"fdAT"):
            start = pos + (12 if kind == b"fdAT" else 8)
            chunk = b"IDAT" + png[start:pos+8+n]
            out[-1] += struct.pack(">I", len(chunk)-4) + chunk + struct.pack(">I", zlib.crc32(chunk))
        pos += n+12
    return ["data:image/png;base64," + base64.b64encode(x+png[-12:]).decode() for x in out]


scores = [list(map(float, s.split())) for s in Path("scores.tsv").read_text().splitlines()[1:]]
with open("overlap.csv") as stream:
    for r in csv.DictReader(stream):
        if r["threshold_mm_h"]=="20" and r["method"]=="motion":
            scores[int(r["minutes"])//2].append(float(r["CSI"]))
data = [frames("history.png"), frames("compare.png"), scores]
html = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arkansas · Rainfall replay</title>
<style>
*{box-sizing:border-box}body{background:#060e19;color:#eff6ff;font:16px system-ui;margin:0}
main{max-width:1080px;margin:auto;padding:18px}header,nav,section,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer{justify-content:space-between}h1{font-size:clamp(21px,3vw,30px);letter-spacing:-1px}
button{font:inherit;font-size:14px;cursor:pointer;color:#c5d5e6;background:#182739;border:1px solid #2a405a;border-radius:7px;padding:9px 14px}
button[aria-pressed=true],#play{background:#51e3c3;color:#081923;font-weight:600}
figure{margin:12px 0;background:#0a1422;border:1px solid #24364d;border-radius:14px}
img{display:block;max-width:100%;margin:auto;border-radius:14px}
section{padding:8px 0}input{flex:1;min-width:100px;accent-color:#51e3c3}
output{font-variant-numeric:tabular-nums}p,footer{color:#a9bdcf;font-size:14px;line-height:1.6}
a{color:#51e3c3}#stats{min-height:24px;color:#ffd28e}
</style>
<main>
<header><h1>Rainfall replay</h1><nav><button id="historyBtn">History → Forecast</button>
<button id="compareBtn">Forecast vs. observed</button></nav></header>
<figure><img id="frame" alt="Rain rate map, north up. The legend shows millimetres per hour."></figure>
<section><button id="play">Play</button><input id="seek" type="range" min="0" max="30" value="30" aria-label="Time">
<output id="clock"></output></section>
<p id="stats"></p>
<p>At 01:00 UTC the radar field is shifted forward at the speed estimated from the previous hour.
Persistence holds the 01:00 field fixed. Errors are grid-wide mean absolute differences against radar estimates.
Overlap is the intersection of forecast and observed heavy rain divided by their union. The forecast cannot create new storms or change their intensity.</p>
<footer><span>Historical experiment · 1 May 2025 · 448 × 320 cells · 2-minute cadence</span>
<a href="https://registry.opendata.aws/noaa-mrms-pds/">NOAA MRMS</a></footer>
</main>
<script>
const [past,comparison,errors]=DATA;
const $=id=>document.getElementById(id);
const slider=$('seek');
let mode=1, timer;
function draw(){
 const i=Number(slider.value), t=i+(mode?30:0), lead=t-30;
 $('frame').src=(mode?comparison:past)[i];
 $('clock').value=String(Math.floor(t/30)).padStart(2,'0')+':'+String(t%30*2).padStart(2,'0')+' UTC';
 $('stats').textContent=lead<=0 ? (lead===0?'Forecast origin · Both methods start from this field.':'Observed radar estimates · Before forecast time')
 : '+'+lead*2+' min   ·   Motion MAE '+errors[lead][1].toFixed(2)+' mm/h   ·   Persistence MAE '+errors[lead][2].toFixed(2)+' mm/h   ·   Overlap at ≥20 mm/h: '+(100*errors[lead][3]).toFixed(1)+'%';
}
function stop(){clearInterval(timer); timer=null; $('play').textContent='Play'}
function toggle(){
 if(timer){stop();return}
 if(slider.value===slider.max){slider.value=0;draw()}
 $('play').textContent='Pause';
 timer=setInterval(()=>{slider.stepUp();draw();if(slider.value===slider.max)stop()},200)
}
function setMode(m){
 stop();mode=m;slider.max=m?30:60;slider.value=m?30:0;
 $('historyBtn').setAttribute('aria-pressed',String(!m));
 $('compareBtn').setAttribute('aria-pressed',String(!!m));draw();
}
slider.oninput=()=>{stop();draw()};
$('historyBtn').onclick=()=>setMode(0);$('compareBtn').onclick=()=>setMode(1);
$('play').onclick=toggle;setMode(1);
</script></html>"""
Path("radar.html").write_text(html.replace("=DATA;", "="+json.dumps(data)+";"))
