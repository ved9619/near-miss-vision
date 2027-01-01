"""Offline report with embedded frames. No web server or remote resources."""
import base64
import json
from video import VideoWriter
import cv2 as cv
import numpy as np


def jpeg(frame):
    return base64.b64encode(cv.imencode('.jpg', frame)[1]).decode()


def report(out, events, background, duration, source):
    h, w = background.shape[:2]
    density = np.zeros((h,w), np.float32)
    for e in events:
        x,y = e['x_px'], e['y_px']
        if 0 <= x < w and 0 <= y < h:
            density[y,x] += 1
    density = cv.GaussianBlur(density, (0,0), max(6,w/40))
    density /= max(density.max(), 1e-12)
    heat = cv.applyColorMap(np.uint8(density*255), cv.COLORMAP_INFERNO)
    alpha = .85*density[:,:,None]**.5
    overlay = np.uint8(background*(.65-.65*alpha)+heat*alpha)
    cv.imwrite(str(out/'heatmap.jpg'), overlay)
    ordered = sorted(events, key=lambda e:-e['priority'])
    cap = cv.VideoCapture(str(out/'review.mp4'))
    fps = cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError('Cannot reopen review video')
    try:
        for rank, e in enumerate(ordered, 1):
            start = max(0, round((e['start_s']-1)*fps))
            e['clip_peak_s'] = (e['peak_frame'] - start) / fps
            stop = min(round(duration*fps), round((e['end_s']+1)*fps)+1)
            e['clip'] = f"event-{rank:03d}.mp4"
            cap.set(cv.CAP_PROP_POS_FRAMES, start)
            clip = VideoWriter(out/e['clip'], fps, (w,h))
            try:
                for _ in range(start, stop):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError('Incomplete event clip')
                    clip.write(frame)
            finally:
                clip.release()
            # Local pages cannot reliably fetch sibling MP4s. Load just the
            # requested clip as a classic script when running under file://.
            payload = base64.b64encode((out/e['clip']).read_bytes()).decode('ascii')
            (out/(e['clip'] + '.js')).write_text(f'saveClip("{e["clip"]}","{payload}");')
            cap.set(cv.CAP_PROP_POS_FRAMES, e['peak_frame'])
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Cannot decode event preview')
            if w > 960:
                frame = cv.resize(frame,(960,round(h*960/w)))
            e['image'] = jpeg(frame)
    finally:
        cap.release()
    data = json.dumps(ordered,default=float).replace('<',r'\u003c')
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Near-Miss Vision • Review</title>
<style>
*{box-sizing:border-box}body{margin:5vw auto;padding:0 4%;max-width:1300px;background:#0b1219;color:#edf4f7;font:16px system-ui}
header,nav{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
small,summary{color:#72dfc1;letter-spacing:2px;font:bold 12px monospace}h1{font-size:clamp(30px,4vw,52px);letter-spacing:-2px;margin:14px 0}
button,select,a{font:inherit;color:inherit;background:#172632;border:1px solid #354955;border-radius:9px;padding:12px;cursor:pointer;text-decoration:none}
button{text-align:left;width:100%;margin:6px 0}button[aria-pressed=true]{border-color:#72dfc1;background:#18332f}
b{color:#ffb37d;float:right}main{display:grid;grid-template-columns:2.4fr 1fr;gap:24px;margin:26px 0}
img{width:100%;border-radius:12px}p{color:#abbecb;line-height:1.6}aside{max-height:65vh;overflow:auto}
@media(max-width:760px){main{grid-template-columns:1fr}}
video{border-radius:12px;background:#101b23;aspect-ratio:16/9;object-fit:contain}
section{min-width:0}summary{cursor:pointer;padding:14px 0}
.tools{margin:14px 0;justify-content:flex-start;gap:8px;font-size:14px}
.tools button{width:auto;margin:0;color:#72dfc1}
#metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
#metrics div{background:#13212d;border-radius:10px;padding:12px;font-size:13px;color:#b6c6d4}
strong,button span{display:block;margin-top:7px}strong{color:white;font-size:clamp(16px,2vw,24px)}
button span{font-size:14px;color:#b6c6d4}aside button:first-child{margin-top:0}
input{accent-color:#72dfc1}label{cursor:pointer}
@media(max-width:520px){.tools>*{padding:8px}#metrics div{padding:8px}strong{font-size:14px}}
</style>
<header><small>NEAR-MISS VISION &nbsp; / &nbsp; SOURCE</small><a id="csv" href="events.csv" download="events.csv">Export all CSV ↓</a></header>
<h1>Interaction review</h1>
<nav><span id="stats"></span><label><input id="repeat" type="checkbox"> Hide single-frame flags</label>
<select aria-label="Sort events" id="sort"><option>Highest priority</option><option>Earliest first</option></select></nav>
<main><section>
<div id="viewer" hidden>
<video id="player" controls playsinline preload="metadata" width="100%"></video>
<nav class="tools">
<button id="peak">Jump to peak</button>
<select id="speed" aria-label="Playback speed"><option value="1">1× speed</option><option value="0.5">0.5× speed</option><option value="0.25">0.25× speed</option></select>
<a id="clip" download>Download clip ↓</a>
</nav>
<div id="metrics"></div>
<p role="status" id="notice"></p></div>
<p id="empty" hidden></p>
</section><aside aria-label="Candidates" id="list"></aside></main>
<details><summary>PLAY FULL RECORDING</summary>
<video controls playsinline preload="none" width="100%" src="review.mp4"></video></details>
<br><small>PREDICTED CLOSEST APPROACH · ALL EVENTS</small><p>Brighter areas show more projected encounters. Each event contributes once.</p>
<img alt="Relative encounter density" src="data:image/jpeg;base64,MAP">
<p>Priority ranks candidates by urgency and projected separation. It is not a collision probability. Verify each interaction in <a href="review.mp4">review.mp4</a></p>
<script>
const events=DATA, el=id=>document.getElementById(id);

function blobUrl(encoded,type){
 const bytes=Uint8Array.from(atob(encoded),char=>char.charCodeAt(0));
 return URL.createObjectURL(new Blob([bytes],{type}));
}
function saveClip(name,encoded){
 const link=document.createElement('a');
 link.href=blobUrl(encoded,'video/mp4');
 link.download=name;
 document.body.append(link);
 link.click();
 link.remove();
 setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
if(location.protocol==='file:'){
 el('csv').href=blobUrl('CSV_PAYLOAD','text/csv');
 el('clip').onclick=event=>{
  event.preventDefault();
  const script=document.createElement('script');
  const name=el('clip').download;
  script.src=name+'.js';
  script.onload=()=>script.remove();
  script.onerror=()=>{
   el('notice').textContent='Offline download unavailable. Open '+name+' in the report folder.';
   script.remove();
  };
  document.body.append(script);
 };
}
const player=el('player');
let selected, clipUrl, pending;
async function loadClip(e){
 // A basic HTTP server may omit byte ranges. A local Blob remains seekable.
 if(pending)pending.abort();
 if(clipUrl)URL.revokeObjectURL(clipUrl);
 player.removeAttribute('src');
 player.load();
 el('peak').disabled=true;
 player.onloadedmetadata=()=>{el('peak').disabled=false;};
 if(location.protocol==='file:'){
  player.src=e.clip;
  return;
 }
 pending=new AbortController();
 const signal=pending.signal;
 try{
  const response=await fetch(e.clip,{signal});
  if(!response.ok)throw Error();
  const media=await response.blob();
  if(signal.aborted)return;
  clipUrl=URL.createObjectURL(media);
  player.src=clipUrl;
 }catch(error){
  if(!signal.aborted)el('notice').textContent='Clip unavailable. Check the report folder.';
 }
}
el('speed').onchange=()=>{
 player.defaultPlaybackRate=player.playbackRate=Number(el('speed').value);
};
el('peak').onclick=()=>{
 player.pause();
 player.currentTime=selected.clip_peak_s;
};
function render(){
 const rows=events.filter(e=>!el('repeat').checked || e.hit_frames>1);
 rows.sort((a,b)=>el('sort').selectedIndex?a.start_s-b.start_s:b.priority-a.priority);
 el('stats').textContent=rows.length+' of '+events.length+' shown  ·  DURATION s recorded';
 el('list').replaceChildren();
 el('viewer').hidden=!rows.length;
 el('empty').hidden=!!rows.length;
 if(!rows.length){
  player.pause();
  el('empty').textContent=events.length?'All flags lasted one frame. Clear the filter to see them.':'No pairs met the configured thresholds.';
  return;
 }
 for(const e of rows){
  const btn=document.createElement('button');
  const score=document.createElement('b');
  score.textContent=e.priority+'/100';
  const time=document.createElement('span');
  time.textContent=e.start_s.toFixed(2)+' s  ·  '+e.hit_frames+(e.hit_frames===1?' frame':' frames');
  btn.append(score,e.first+' × '+e.second,time);
  btn.onclick=()=>{
   for(const item of el('list').children)item.setAttribute('aria-pressed',item===btn);
   selected=e;
   player.pause();
   player.poster='data:image/jpeg;base64,'+e.image;
   loadClip(e);
   el('notice').textContent='';
   el('clip').download=e.clip;
   el('clip').href=e.clip;
   el('metrics').replaceChildren();
   for(const [label,value] of [['Peak time',e.peak_s.toFixed(2)+' s'],['Initial lead',e.initial_lead_s.toFixed(2)+' s'],['Min. projected gap',e.min_predicted_gap_px.toFixed(1)+' px']]){
    const cell=document.createElement('div'),number=document.createElement('strong');
    number.textContent=value;
    cell.append(label,number);
    el('metrics').append(cell);
   }
  };
  el('list').append(btn);
 }
 el('list').firstChild.click();
}
el('repeat').onchange=render;
el('sort').onchange=render;
render();
</script></html>"""
    (out/'index.html').write_text(page.replace('SOURCE',source).replace('DURATION',f'{duration:.1f}')
                                .replace('CSV_PAYLOAD',base64.b64encode((out/'events.csv').read_bytes()).decode())
                                .replace('MAP',jpeg(overlay)).replace('DATA',data))
