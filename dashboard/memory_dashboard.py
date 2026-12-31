"""Read-only local dashboard for PipelineAssembly memories.
 
    python memory_dashboard.py path/to/memories.db [--port 8765]
 
Needs numpy; the load checker and health check also need pandas and: pip install AbstractIntegratedModule Drift checks write their results to <database>.drift.json.
The database itself only changes when started with --allow-delete (Cleanup page), and never unpickles model_blob.
"""
import argparse, io, json, math, sqlite3, threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from contextlib import closing
import numpy as np
from scipy.stats import wasserstein_distance
 
import hashlib, hmac, os, secrets, sys, warnings
import pandas as pd
 
import ast
import sklearn.linear_model, sklearn.neural_network
from sklearn import metrics
 
 
DB = None
ALLOW_DELETE = False
PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Model memories</title>
<style>
:root{color-scheme:light;--bg:#f5f7f8;--card:#fff;--ink:#17262f;--mute:#5b6c76;--line:#d5dde1;--bar:#147d73;--neg:#b4512d;--warn:#8a5a00}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#121a1f;--card:#1a242a;--ink:#e5edf0;--mute:#9aabb4;--line:#2f3d45;--bar:#4cc2b4;--neg:#ec8f6c;--warn:#e8b75a}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:24px 16px}a{color:var(--bar)}h1{font-size:28px;margin:8px 0}h2{font-size:19px;margin:32px 0 8px}
input{width:100%;box-sizing:border-box;padding:10px;font:inherit;background:var(--card);color:inherit;border:1px solid var(--line)}
.item{display:block;padding:14px;background:var(--card);border-bottom:1px solid var(--line);color:inherit;text-decoration:none}
.item:hover,.item:focus{outline:2px solid var(--bar)}small,.mute{color:var(--mute)}.warn{color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
.box{background:var(--card);padding:12px;border:1px solid var(--line);min-width:0}
.row{display:grid;grid-template-columns:40% 1fr 62px;gap:8px;font-size:13px;align-items:center;overflow-wrap:anywhere}
.bar{height:10px;background:var(--bar)}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}pre{overflow:auto;max-height:360px;font-size:12px}
.stats{display:flex;gap:28px;flex-wrap:wrap;margin:4px 0 14px;color:var(--mute)}.stats b{font-size:26px;color:var(--ink);margin-right:6px}
.mix{display:flex;gap:2px;height:14px;margin-bottom:10px}.mix button{border:0;padding:0;min-width:14px;background:var(--c);cursor:pointer}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{font:inherit;font-size:13px;border:1px solid var(--line);border-left:6px solid var(--c);background:var(--card);color:inherit;padding:4px 10px;cursor:pointer}
.chip[aria-pressed=true]{border-color:var(--c);box-shadow:inset 0 0 0 1px var(--c);font-weight:600}
.tools{display:flex;gap:8px;margin:14px 0;flex-wrap:wrap}.tools input{flex:1;min-width:200px;width:auto}
select,.btn{font:inherit;padding:8px 10px;background:var(--card);color:inherit;border:1px solid var(--line);cursor:pointer}
.mem{background:var(--card);border:1px solid var(--line);border-left:8px solid var(--c);margin-bottom:8px}
.mem summary{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:14px;cursor:pointer}.mem summary b{font-size:18px}
.mem[open] summary{border-bottom:1px solid var(--line)}.body{padding:0 14px 14px}.body h3{font-size:14px;margin:14px 0 6px}
.tag{display:inline-block;font-size:13px;border:1px solid var(--line);padding:2px 8px;margin:0 4px 4px 0;overflow-wrap:anywhere}.tag i{font-style:normal;color:var(--mute);margin-right:6px}
.body .box{border:0;padding:0}:focus-visible{outline:3px solid var(--bar);outline-offset:2px}
 
/* motion and style layer */
:root{--glow:#6d5efc;--glow2:#12b5a5}
body{background:radial-gradient(900px 500px at 10% -10%,color-mix(in srgb,var(--glow) 22%,transparent),transparent),radial-gradient(800px 500px at 100% 0,color-mix(in srgb,var(--glow2) 22%,transparent),transparent),var(--bg);background-attachment:fixed;min-height:100vh}
h1{font:700 clamp(30px,6vw,48px)/1.1 Bahnschrift,"Avenir Next",ui-rounded,system-ui,sans-serif;background:linear-gradient(90deg,var(--ink),var(--glow),var(--glow2),var(--ink));background-size:300%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 9s linear infinite}
.mem,.box,input,select,.btn,.chip{border-radius:12px}.mem,.box{background:color-mix(in srgb,var(--card) 82%,transparent);backdrop-filter:blur(8px);transition:transform .25s,box-shadow .25s}
.mem:hover,.grid .box:hover{transform:translateY(-3px);box-shadow:0 10px 30px color-mix(in srgb,var(--c,var(--glow)) 30%,transparent)}
.btn,.chip{transition:transform .15s,box-shadow .2s}.btn:hover,.chip:hover{transform:translateY(-2px);box-shadow:0 4px 14px color-mix(in srgb,var(--glow) 35%,transparent)}.btn:active,.chip:active{transform:scale(.96)}
.bar{border-radius:9px;background:linear-gradient(90deg,var(--bar),var(--glow));transform-origin:left;animation:grow .9s cubic-bezier(.2,.8,.2,1) both}
.fresh>*,.fresh .mem,.fresh .box{animation:rise .55s calc(var(--i,0)*55ms) both}
.mem[open] .body{animation:rise .35s both}.mix{border-radius:9px;overflow:hidden}.mix button{transition:filter .2s}.mix button:hover{filter:brightness(1.3)}
.map{position:relative;height:230px;margin:0 0 16px;border-radius:18px;overflow:hidden;background:radial-gradient(circle,#232452,#0c1022)}
.orb{position:absolute;border:0;border-radius:50%;padding:0;cursor:pointer;translate:-50% -50%;background:radial-gradient(circle at 30% 30%,#fff,var(--c) 45%);box-shadow:0 0 18px 3px var(--c);animation:float 6s ease-in-out infinite alternate;transition:scale .2s,opacity .3s}
.orb:hover,.orb:focus-visible{scale:1.5;z-index:2}.orb.dim{opacity:.15}.map p{position:absolute;left:14px;bottom:8px;margin:0;color:#dfe3ff;font-size:13px;pointer-events:none}
@keyframes rise{from{opacity:0;transform:translateY(18px)}}@keyframes grow{from{transform:scaleX(0)}}
@keyframes shine{to{background-position:300%}}@keyframes float{to{transform:translate(10px,-14px)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
nav{display:flex;gap:4px;flex-wrap:wrap;max-width:960px;margin:auto;padding:10px 16px 0}
nav a{padding:6px 12px;border-radius:8px;text-decoration:none}nav a[aria-current=page]{background:var(--card);font-weight:600;box-shadow:inset 0 -2px 0 var(--bar)}
</style><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap">
<style id="px">
/* pixel theme: the button in the navigation bar switches it off */
:root{--bg:#e8e4f8;--card:#fffdf5;--ink:#1d1636;--mute:#564d7a;--line:#1d1636;--bar:#0b6b62;--neg:#c2371f;--warn:#8f4a00;--shade:#1d163655;--glow:#5b3fd6;--px:3px}
@media(prefers-color-scheme:dark){:root{--bg:#15102b;--card:#241c46;--ink:#f4f0ff;--mute:#b8aee0;--line:#8d7fd6;--bar:#4ef0c0;--neg:#ff8a70;--warn:#ffd23f;--shade:#000a;--glow:#b69cff}}
*{border-radius:0!important;backdrop-filter:none!important}
body{font:20px/1.3 VT323,ui-monospace,monospace;background:linear-gradient(var(--shade) 1px,transparent 1px) 0 0/100% 4px,var(--bg);background-blend-mode:soft-light}
h1,h2,h3,nav a,.btn,.stats b,th{font-family:"Press Start 2P",ui-monospace,monospace}
h1{font-size:clamp(18px,4vw,28px);line-height:1.5;color:var(--ink);background:none;-webkit-text-fill-color:currentColor;text-shadow:4px 4px 0 var(--glow);animation:none;overflow-wrap:anywhere}
h2{font-size:14px;line-height:1.6}.body h3{font-size:11px}th{font-size:10px}.stats b{font-size:18px}
small,.row,.chip,.tag,.map p{font-size:17px}pre{font:16px/1.3 VT323,monospace}
.mem,.box,input,select,.btn,.chip,.tag,.map,pre{border:var(--px) solid var(--line);box-shadow:5px 5px 0 var(--shade)}
.mem,.box{background:var(--card)}.mem{border-left:12px solid var(--c)}.body .box{border:0;box-shadow:none}
.mem:hover,.grid .box:hover{transform:translate(-2px,-2px);box-shadow:7px 7px 0 var(--c,var(--glow))}
.btn,nav a{font-size:10px;line-height:1.6}.btn{padding:10px 12px}
.btn:hover,.chip:hover{transform:translate(-1px,-1px);box-shadow:6px 6px 0 var(--shade)}
.btn:active,.chip:active{transform:translate(5px,5px);box-shadow:none}
.chip{border-left:10px solid var(--c)}.chip[aria-pressed=true]{background:var(--c);color:#111;box-shadow:none}
nav{gap:10px}nav a{background:var(--card);border:var(--px) solid var(--line);box-shadow:4px 4px 0 var(--shade);color:var(--ink)}
nav a[aria-current=page]{background:var(--glow);color:var(--bg);box-shadow:none;transform:translate(4px,4px)}
.bar{height:14px;background:repeating-linear-gradient(90deg,var(--bar) 0 8px,transparent 8px 10px);animation:grow .6s steps(8) both}
.mix{height:20px;border:var(--px) solid var(--line)}
table{border:var(--px) solid var(--line);background:var(--card)}td,th{border-bottom:2px dashed var(--shade)}
.map{background:radial-gradient(#fff6 1px,transparent 1.5px) 0 0/28px 28px,#100b26}
.map svg line{stroke-dasharray:4 4;stroke-width:3;shape-rendering:crispEdges}
.orb{background:var(--c);box-shadow:inset -4px -4px 0 #0005,inset 4px 4px 0 #fff8,0 0 0 2px #100b26}
.fresh>*,.fresh .mem,.fresh .box{animation:rise .3s steps(4) calc(var(--i,0)*45ms) both}
:focus-visible{outline:4px dashed var(--glow);outline-offset:3px}
input[type=range]{box-shadow:none;border:0;accent-color:var(--glow)}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style><nav aria-label="Pages"><a href="#">Library</a><a href="#!check">Why didn’t my model load?</a><a href="#!health" id="hl">Health check</a><a href="#!history">Load history</a><a href="#!compare">Compare</a><a href="#!cleanup">Cleanup</a><button class="btn" id="theme" type="button"></button></nav><main id="app">Loading…</main><script>
const app=document.getElementById("app");
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
const num=v=>typeof v=="number"?+v.toPrecision(4):v;
const show=v=>v===null?"none":typeof v=="object"?JSON.stringify(v):num(v);
const size=s=>{const d=(String(s).match(/\d+/g)||[]);return d.length?`${d[0]} rows, ${d.slice(1).reduce((a,b)=>a*b,1)} column(s)`:"size unknown"};
const table=(head,rows)=>`<div class="scroll"><table><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr>${rows.map(r=>`<tr>${r.map(c=>`<td>${esc(show(c))}</td>`).join("")}</tr>`).join("")}</table></div>`;
function bars(c){const max=Math.max(...c.items.map(i=>Math.abs(i[1])))||1;
 return `<div class="box"><b>${esc(c.title)}</b>${c.items.map(([l,v])=>`<div class="row"><span>${esc(l)}</span><div><div class="bar" style="width:${Math.abs(v)/max*100}%;${v<0?"background:var(--neg)":""}"></div></div><span>${esc(num(v))}</span></div>`).join("")}</div>`}
async function get(u){const r=await fetch(u),d=await r.json();if(!r.ok)throw Error(d.error);return d}
const HUES={"Neural network":"#8566d9","Logistic regression":"#2f7fd1","Linear or Ridge":"#178f7e","SGD":"#c27a12","Random forest":"#4d8f2f","Isolation forest":"#c2466d"};
const family=m=>Object.keys(HUES).find(k=>m.kind.startsWith(k))||"Other";
const hue=f=>HUES[f]||"#77858e";
const ui={text:"",family:"",sort:"new",open:new Set()};
const dims=s=>(String(s).match(/\d+/g)||[0]).map(Number);
const tags=o=>Object.entries(o).map(([k,v])=>`<span class="tag"><i>${esc(k.replace(/_/g," "))}</i>${esc(show(v))}</span>`).join("");
function body(m){
 const facts={};if(m.classes)facts["possible answers"]=m.classes.join(", ");if(m.layers)facts["network layers"]=m.layers.join(" → ");if(m.trees)facts.trees=m.trees;
 facts["stored size"]=m.kb.toFixed(1)+" KB";
 return `<div class="body"><h3>At a glance</h3>${tags(facts)}<h3>Input columns</h3>${m.columns.map(c=>`<span class="tag">${esc(c)}</span>`).join("")}
 ${m.top?`<h3>Strongest weights</h3>${bars(m.top)}`:""}<h3>Settings</h3>${Object.keys(m.settings).length?tags(m.settings):'<span class="mute">Not readable for this model.</span>'}
 <p><a href="#${encodeURIComponent(m.memory_name)}">See charts and full details</a></p></div>`}
async function library(){
 const all=await get("/api/memories");
 const count={};all.forEach(m=>count[family(m)]=(count[family(m)]||0)+1);
 app.innerHTML=`<h1>Model memories</h1>
 <div class="stats"><span><b>${all.length}</b>saved models</span><span><b>${Object.keys(count).length}</b>model families</span><span><b>${(all.reduce((a,m)=>a+m.kb,0)/1024).toFixed(2)}</b>MB of samples and saved forests</span></div>
 ${all.some(m=>m.drift)?`<p class="warn" role="alert"><b>Data drift found in ${all.filter(m=>m.drift).length} model(s).</b> <a href="#!health">See which</a></p>`:""}
 <div class="mix">${Object.entries(count).map(([f,n])=>`<button data-f="${esc(f)}" style="--c:${hue(f)};flex:${n}" title="${esc(f)}: ${n}" aria-label="Show ${esc(f)}"></button>`).join("")}</div>
 <div class="chips">${Object.entries(count).map(([f,n])=>`<button class="chip" data-f="${esc(f)}" style="--c:${hue(f)}">${esc(f)} (${n})</button>`).join("")}</div>
 <div class="tools"><input id="q" placeholder="Search a model, column or setting" aria-label="Search" value="${esc(ui.text)}">
 <select id="sort" aria-label="Sort by"><option value="new">Newest first</option><option value="rows">Most training rows</option><option value="kb">Largest stored size</option><option value="kind">Model kind A to Z</option></select>
 <button class="btn" id="all">Open all</button><button class="btn" id="none">Close all</button></div><div id="list"></div>`;
 const $=id=>document.getElementById(id);$("sort").value=ui.sort;
 let shown=[];
 const draw=()=>{const t=ui.text.toLowerCase();
  shown=all.filter(m=>(!ui.family||family(m)==ui.family)&&[m.memory_name,m.kind,m.model_type,...m.columns,...Object.entries(m.settings).map(([k,v])=>k+" "+show(v))].join(" ").toLowerCase().includes(t));
  if(ui.sort=="rows")shown.sort((a,b)=>dims(b.x_shape)[0]-dims(a.x_shape)[0]);
  if(ui.sort=="kb")shown.sort((a,b)=>b.kb-a.kb);
  if(ui.sort=="kind")shown.sort((a,b)=>a.kind.localeCompare(b.kind));
  app.querySelectorAll(".chip").forEach(c=>c.setAttribute("aria-pressed",c.dataset.f==ui.family));
  $("list").innerHTML=shown.map((m,i)=>`<details class="mem" data-i="${i}" style="--c:${hue(family(m))}" ${ui.open.has(m.memory_name)?"open":""}>
   <summary><span><b>${esc(m.kind)}</b><br><small>${esc(m.memory_name)}</small>${m.warning?`<br><small class="warn">${esc(m.warning)}</small>`:""}${m.copies?`<br><small class="warn">Same data and model key as ${m.copies} other(s)${m.older_copy?", older copy":", newest"}</small>`:""}</span>
   <small>${esc(size(m.x_shape))}<br>${esc(m.created_at?m.created_at+" UTC":"time unknown")}</small></summary>${body(m)}</details>`).join("")||"<p>No model matches. Clear the search or choose another family.</p>";
  $("list").querySelectorAll("details").forEach(d=>d.ontoggle=()=>{const n=shown[d.dataset.i].memory_name;d.open?ui.open.add(n):ui.open.delete(n)})};
 app.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{ui.family=ui.family==b.dataset.f?"":b.dataset.f;draw()});
 $("q").oninput=e=>{ui.text=e.target.value;draw()};
 $("sort").onchange=e=>{ui.sort=e.target.value;draw()};
 $("all").onclick=()=>{shown.forEach(m=>ui.open.add(m.memory_name));draw()};
 $("none").onclick=()=>{ui.open.clear();draw()};
 draw()}
async function memory(name){
 const m=await get("/api/memory?name="+encodeURIComponent(name));
 app.innerHTML=`<a href="#">Back to all memories</a><h1>${esc(m.kind)}</h1><p>Learned from ${esc(size(m.x_shape))}. <small>${esc(m.memory_name)}</small></p>${m.warning?`<p class="warn">${esc(m.warning)}</p>`:""}
 ${table(["About","Value"],Object.entries(m.facts))}
 <h2>Training data</h2><p class="mute">From a stored sample of ${m.sample_rows} rows. Missing values were already filled in with the middle value (median). Number bars count rows.</p>${m.chart_error?`<p class="warn">Could not read the sample: ${esc(m.chart_error)}</p>`:""}<div class="grid">${m.charts.map(bars).join("")}</div>
 ${m.weights.length?`<h2>What the model learned</h2><p class="mute">Larger bars have more influence on the prepared (scaled) inputs. This is not proof of cause and effect. Up to 25 are shown.</p><div class="grid">${m.weights.map(bars).join("")}</div>`:`<h2>What the model learned</h2><p class="mute">This kind of model cannot be summarized as one weight per column.</p>`}
 ${m.preparation.length?`<h2>How data is prepared</h2>${table(["Column","Fills missing values with","Average","Typical spread"],m.preparation.map(r=>r.map(v=>v??"")))}`:""}
 <h2>Settings</h2>${Object.keys(m.settings).length?table(["Setting","Value"],Object.entries(m.settings)):'<p class="mute">No settings are readable without loading the saved model, which this dashboard never does.</p>'}
 <details><summary>Advanced: raw stored record</summary><pre>${esc(JSON.stringify(m.raw,null,1))}</pre></details>`;extras(m);tryBox(m);batchBox(m);driftBox(m);scoreBox(m,m.scores)}
async function healthPage(){
 const h=await get("/api/health"),bad=h.filter(m=>m.issues.length).length;
 app.innerHTML=`<a href="#">Back to all memories</a><h1>Health check</h1><p>${bad?`${bad} of ${h.length} models need attention.`:`No problems found in ${h.length} models.`}</p>`+h.map(m=>
  `<div class="mem" style="--c:${m.issues.length?"#c27a12":"#4d8f2f"}"><div class="body"><p><a href="#${encodeURIComponent(m.name)}">${esc(m.name)}</a>: ${m.issues.length?"":"OK"}</p>${m.issues.map(i=>`<p class="warn">${esc(i)}</p>`).join("")}</div></div>`).join("")}
async function checkPage(){
 const all=await get("/api/memories");
 app.innerHTML=`<a href="#">Back to all memories</a><h1>Why didn’t my model load?</h1><p class="mute">Choose the training data you pass to load_model, as a CSV with a header row and no extra index column. It stays on this computer.</p>
 <p><label>CSV file <input type="file" id="file" accept=".csv"></label></p>
 <p><label>Model key <select id="key">${[...new Set(all.map(m=>m.model_type))].map(k=>`<option>${esc(k)}</option>`).join("")}</select></label></p>
 <p><label>Target column <select id="target"></select></label></p>
 <p><label><input type="checkbox" id="exact" style="width:auto" checked> Require identical data (require_exact=True)</label></p>
 <button class="btn" id="go">Check loading</button><div id="out" aria-live="polite"></div>`;
 const $=id=>document.getElementById(id);let csv="";
 picker(t=>csv=t);
 $("go").onclick=async()=>{const out=$("out");if(!csv){out.textContent="Choose a CSV file first.";return}out.textContent="Checking…";
  try{const r=await fetch("/api/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({csv,key:$("key").value,target:$("target").value,require_exact:$("exact").checked})}),d=await r.json();
   if(!r.ok)throw Error(d.error);
   out.innerHTML=`<h2>${esc(d.title)}</h2><p>${esc(d.advice)}</p>${d.name?`<p>Closest model: <a href="#${encodeURIComponent(d.name)}">${esc(d.name)}</a>, similarity ${d.similarity}%</p>`:""}<p class="mute">Status: ${esc(d.status)}</p>`;ranking(out,d.candidates,$("exact").checked);
   if(d.columns)out.insertAdjacentHTML("beforeend",`<h2>Columns compared with ${esc(d.compared)}</h2>${table(["Column","Compared with stored sample","Detail","Missing in your CSV"],d.columns.map(c=>[c[0],({DRIFTED:"differs",watch:"differs slightly",stable:"similar"})[c[1]]||c[1],c[2].replace(" then, "," stored, ").replace(" now"," in your CSV"),c[3]]))}`);
   else if(d.columns_note)out.insertAdjacentHTML("beforeend",`<p class="mute">Columns not compared: ${esc(d.columns_note)}</p>`)}
  catch(e){out.textContent=e.message}}}
function tryBox(m){
 if(!m.scorable)return;
 const box=document.createElement("section");
 box.innerHTML=`<h2>Try a prediction</h2><p class="mute">Number fields start at the typical training value. Leave one empty to treat it as missing.</p><div class="grid">${m.inputs.map((c,i)=>`<label>${esc(c.name)}<br>${c.choices?`<select data-i="${i}" style="width:100%">${c.choices.map(v=>`<option>${esc(v)}</option>`).join("")}</select>`:`<input type="number" step="any" data-i="${i}" value="${esc(num(c.typical)??"")}">`}</label>`).join("")}</div><p><button class="btn">Predict</button></p><div aria-live="polite"></div>`;
 app.querySelector("h1").nextElementSibling.after(box);
 const out=box.lastElementChild;let turn=0;
 box.oninput=()=>{turn++;out.innerHTML=""};
 box.querySelector("button").onclick=async()=>{const mine=++turn,values=Object.fromEntries([...box.querySelectorAll("[data-i]")].map(e=>[m.inputs[e.dataset.i].name,e.value]));
  try{const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:m.memory_name,values})}),d=await r.json();
   if(mine!=turn)return;if(!r.ok)throw Error(d.error);
   out.innerHTML=`<p>Prediction: <b>${esc(show(d.prediction))}</b></p>${d.chances.length?bars({title:"Chance of each answer",items:d.chances}):""}${d.parts?bars(d.parts)+`<p class="mute">${esc(d.note)}</p>`:'<p class="mute">Per-input contributions are only available for linear models.</p>'}`}
  catch(e){out.textContent=e.message}}}
function scoreBox(m,runs){
 if(!m.scorable)return;
 let box=app.querySelector("#scores");
 if(!box){box=document.createElement("section");box.id="scores";app.appendChild(box)}
 if(!runs?.length){box.innerHTML='<h2>Score history</h2><p class="mute">No tests yet. Results from “Test on new data” and Compare are saved here.</p>';return}
 const main=r=>r.measures[0],name=main(runs[runs.length-1])[0],latest=runs[runs.length-1];
 // only the same test file gives a fair trend
 const same=runs.filter(r=>r.test_id==latest.test_id&&main(r)[0]==name);
 box.innerHTML=`<h2>Score history</h2>${same.length>1?bars({title:`${name} on ${latest.file}, oldest first`,items:same.slice(-20).map((r,i)=>[`${i+1}. ${r.tested}`,Number(main(r)[1])])}):'<p class="mute">Test the same file again after retraining to see a trend.</p>'}${table(["Tested","File","Rows",name,"Model version","Note"],[...runs].reverse().map(r=>[r.tested,`${r.file} (${r.test_id})`,r.rows,main(r)[0]==name?main(r)[1]:"different measure",r.model_id,r.same_data?"training data, too optimistic":""]))}`}
function batchBox(m){
 if(!m.scorable)return;
 const box=document.createElement("section"),key="names:"+m.memory_name;
 box.innerHTML=`<h2>Batch predictions</h2><p class="mute">Upload a CSV of inputs. The least confident rows come first, so you know what to check by hand.</p><p><input type="file" accept=".csv" aria-label="CSV to predict"> <button class="btn">Predict all</button></p><div></div><div aria-live="polite"></div>`;
 app.querySelector("h1").nextElementSibling.after(box);
 const file=box.querySelector("input"),[nameBox,out]=box.querySelectorAll("div");let names={},turn=0;
 try{names=JSON.parse(localStorage.getItem(key))||{}}catch(e){}
 file.onchange=()=>{turn++;out.innerHTML=""};
 box.querySelector("button").onclick=async()=>{const f=file.files[0],mine=++turn;if(!f){out.textContent="Choose a CSV file first.";return}out.textContent="Predicting…";
  try{const r=await fetch("/api/batch",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:m.memory_name,csv:await f.text(),names})}),d=await r.json();
   if(mine!=turn)return;if(!r.ok)throw Error(d.error);draw(d)}catch(e){out.textContent=e.message}};
 function draw(d){const sure=d.classes.length>0,rows=sure?[...d.rows].sort((a,b)=>a[2]-b[2]):d.rows;
  nameBox.innerHTML=sure&&d.classes.length<=20?`<details><summary>Name the classes</summary>${d.classes.map((c,i)=>`<p><label>${esc(c)} <input data-c="${i}" value="${esc(names[c]??"")}"></label></p>`).join("")}<p class="mute">Press “Predict all” again to apply.</p></details>`:"";
  nameBox.oninput=e=>{const c=d.classes[e.target.dataset.c];e.target.value?names[c]=e.target.value:delete names[c];try{localStorage.setItem(key,JSON.stringify(names))}catch(x){}};
  out.innerHTML=(sure?'<p><label>Review rows below <b></b> confidence<input type="range" min="0" max="100" value="70"></label></p><p class="mute">Confidence is the model’s own estimate, not the measured chance of being right.</p>':'<p class="mute">This model gives no confidence values.</p>')+'<p><button class="btn">Download all as CSV</button></p><div></div>';
  const range=out.querySelector("input"),list=out.lastElementChild;
  const show200=()=>{const t=range?+range.value:0,low=sure?rows.filter(r=>r[2]*100<t):rows;
   if(range)out.querySelector("b").textContent=t+"%";
   list.innerHTML=`<p>${sure?`<b>${low.length}</b> of ${rows.length} rows to review.`:`${rows.length} rows.`}${low.length>200?" Showing the first 200.":""}</p>`+(low.length?table(["CSV row","Prediction","Confidence","Top classes"],low.slice(0,200).map(r=>[r[0],r[1],r[2]===null?"none":(r[2]*100).toFixed(1)+"%",r[3]])):"")};
  if(range)range.oninput=show200;show200();
  out.querySelector("button").onclick=()=>{const cell=v=>{v=String(v??"");if(/^[=+@\t]|^-(?![\d.])/.test(v))v="'"+v;return `"${v.replace(/"/g,'""')}"`};
   const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([[["row","prediction","confidence","top_classes"],...d.rows].map(r=>r.map(cell).join(",")).join("\n")],{type:"text/csv"}));a.download="predictions.csv";a.click();URL.revokeObjectURL(a.href)}}}
function driftBox(m){
 const box=document.createElement("section");
 box.innerHTML=`<h2>Check for data drift</h2><p class="mute">Upload recent production inputs as CSV with a header row. No true answers needed. The result is remembered and raises an alert.</p><p><input type="file" id="prod" accept=".csv" aria-label="Production CSV"> <button class="btn" id="drift">Check drift</button></p><div id="dout" aria-live="polite"></div>`;
 app.querySelector("h1").nextElementSibling.after(box);
 const f=box.querySelector("#prod"),out=box.querySelector("#dout");
 box.querySelector("#drift").onclick=async()=>{const file=f.files[0];if(!file){out.textContent="Choose a CSV file first.";return}out.textContent="Checking…";
  try{const r=await fetch("/api/drift",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:m.memory_name,file:file.name,csv:await file.text()})}),d=await r.json();
   if(!r.ok)throw Error(d.error);
   result(d,`Just checked ${file.name}`);healthCount()}
  catch(e){out.textContent=e.message}}
 function result(d,when){const n=d.drifted.length,skipped=d.columns.filter(c=>c[1]=="not checked").length;
  out.innerHTML=`<p class="mute">${esc(when)}</p><p class="${n?"warn":""}" role="alert"><b>${n?`Drift in ${n} column(s).`:"No drift found in the checked columns."}</b> ${d.rows} rows, ${skipped} column(s) not checked.</p>${table(["Column","Status","Detail","Missing now"],d.columns)}`}
 const last=m.drift_check;if(last?.columns)result(last,`Last check: ${last.checked}, file ${last.file}`)}
function ranking(out,list,strict){
 if(!list?.length)return;
 out.insertAdjacentHTML("beforeend",`<h2>All candidates</h2><p><label>Similarity threshold <b id="tv"></b><input type="range" id="th" min="0" max="100" value="90"></label></p><div id="rank"></div>`);
 const th=out.querySelector("#th"),best=list.find(c=>!c.skip);
 const draw=()=>{const t=+th.value;out.querySelector("#tv").textContent=t+"%";
  const result=c=>{if(c.skip)return c.skip;const ok=c.exact||c.similarity*100>=t;
   if(c!==best)return ok?"Passes, but ranked lower":"Below threshold";
   if(strict&&!c.exact)return "Closest, rejected: not identical";
   return ok?"Picked":"Closest, but below threshold"};
  out.querySelector("#rank").innerHTML=table(["Model","Saved","Similarity","Identical data","Result"],list.map(c=>[c.name,c.saved||"unknown",c.similarity===null?"not scored":(c.similarity*100).toFixed(1)+"%",c.exact?"yes":"no",result(c)]))+(strict?'<p class="mute">The threshold only matters when "Require identical data" is off.</p>':"")};
 th.oninput=draw;draw()}
function versus(){
 const box=document.createElement("section");
 box.innerHTML=`<h2>Score both on the same data</h2><p class="mute">CSV with a header row, the input columns and the true answers.</p><p><input type="file" id="file" accept=".csv" aria-label="CSV file"></p><p><label>Target column <select id="target"></select></label> <button class="btn" id="go">Score A and B</button></p><div id="out" aria-live="polite"></div>`;
 app.appendChild(box);
 const $=id=>document.getElementById(id);let csv="",turn=0;
 const reset=()=>{turn++;$("out").innerHTML=""};
 picker(t=>{csv=t;reset()});["a","b","target"].forEach(i=>$(i).addEventListener("change",reset));
 $("go").onclick=async()=>{const out=$("out");if(!csv){out.textContent="Choose a CSV file first.";return}
  reset();const mine=turn;out.textContent="Scoring…";
  const res=await Promise.allSettled(["a","b"].map(async i=>{const r=await fetch("/api/score",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({csv,name:$(i).value,target:$("target").value,file:$("file").files[0]?.name})}),d=await r.json();if(!r.ok)throw Error(d.error);return d}));
  if(mine!=turn)return;
  const [a,b]=res.map(r=>r.value),val=(d,k)=>d?.measures.find(m=>m[0]==k)?.[1];
  const names=[...new Set([a,b].flatMap(d=>d?d.measures.map(m=>m[0]):[]))];
  const better=(k,x,y)=>x===undefined||y===undefined||/always/i.test(k)?"":x===y?"Tie":(/error/i.test(k)?x<y:x>y)?"A":"B";
  out.innerHTML=res.map((r,i)=>r.reason?`<p class="warn">${"AB"[i]}: ${esc(r.reason.message)}</p>`:r.value.same_data?`<p class="warn">${"AB"[i]} was trained on this exact data, so its results are too optimistic.</p>`:"").join("")+(names.length?table(["Measure","A","B","Better"],names.map(k=>[k,val(a,k)??"not available",val(b,k)??"not available",better(k,val(a,k),val(b,k))])):"")}}
function picker(done){const f=document.getElementById("file"),sel=document.getElementById("target");
 f.onchange=async()=>{const csv=f.files[0]?await f.files[0].text():"";done(csv);
  const head=(csv.replace(/^\uFEFF/,"").split(/\r?\n/)[0].match(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)||[]).map(h=>h.replace(/,$/,"").replace(/^"|"$/g,"").replace(/""/g,'"')).filter(Boolean);
  sel.innerHTML=head.map(h=>`<option>${esc(h)}</option>`).join("");sel.selectedIndex=head.length-1}}
function extras(m){
 const box=document.createElement("section");
 box.innerHTML=`<h2>Test on new data</h2>${m.scorable?`<p class="mute">CSV with a header row, the same input columns and the true answers. Use data the model has not seen.</p>
 <p><input type="file" id="file" accept=".csv" aria-label="CSV file"></p><p><label>Target column <select id="target"></select></label> <button class="btn" id="go">Test model</button></p><div id="out" aria-live="polite"></div>`:'<p class="mute">Not available for forests or custom models.</p>'}
 <h2>Share and reuse</h2><p><label><input type="checkbox" id="withdata" style="width:auto"> Include training data charts (they show real values)</label></p><button class="btn" id="report">Download report</button>
 ${m.snippet?`<h3>Python code to load this kind of model</h3><pre>${esc(m.snippet)}</pre><button class="btn" id="copy">Copy code</button>`:""}`;
 app.appendChild(box);
 const $=id=>document.getElementById(id);let csv="";
 if(m.scorable){picker(t=>csv=t);
  $("go").onclick=async()=>{const out=$("out");if(!csv){out.textContent="Choose a CSV file first.";return}out.textContent="Testing…";
   try{const r=await fetch("/api/score",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({csv,name:m.memory_name,target:$("target").value,file:$("file").files[0]?.name})}),d=await r.json();
    if(d.history)scoreBox(m,d.history);
    if(!r.ok)throw Error(d.error);
    out.innerHTML=`<p>Tested on ${d.rows} rows.</p>${d.same_data?'<p class="warn">This is the training data, so these results are too optimistic.</p>':""}${table(["Measure","Result"],d.measures)}${d.matrix?`<h3>True answer (rows) against predicted (columns)</h3>${table(["",...d.labels.map(esc)],d.matrix.map((r,i)=>[d.labels[i],...r]))}`:""}`}
   catch(e){out.textContent=e.message}}}
 if(m.snippet)$("copy").onclick=async e=>{try{await navigator.clipboard.writeText(m.snippet);e.target.textContent="Copied"}catch{e.target.textContent="Select the code and copy it"}};
 $("report").onclick=()=>{const c=app.cloneNode(true);c.querySelectorAll("section,details,a").forEach(n=>n.remove());
  if(!$("withdata").checked){const h=[...c.querySelectorAll("h2")].find(h=>h.textContent=="Training data");while(h&&h.nextElementSibling&&h.nextElementSibling.tagName!="H2")h.nextElementSibling.remove();h?.remove()}
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([`<!doctype html><meta charset="utf-8"><title>Model report</title>${document.querySelector("style").outerHTML}<main>${c.innerHTML}</main>`],{type:"text/html"}));
  a.download="model_report.html";a.click();URL.revokeObjectURL(a.href)}}
async function comparePage(){
 const all=await get("/api/memories");
 const options=all.map(m=>`<option value="${esc(m.memory_name)}">${esc(m.kind+" | "+m.memory_name)}</option>`).join("");
 app.innerHTML=`<a href="#">Back to all memories</a><h1>Compare two memories</h1><div class="grid"><label>First (A)<br><select id="a" style="width:100%">${options}</select></label><label>Second (B)<br><select id="b" style="width:100%">${options}</select></label></div>
 <p><label><input type="checkbox" id="diff" style="width:auto" checked> Show only rows that differ</label></p><div id="cmp" aria-live="polite"></div>`;
 const $=id=>document.getElementById(id);$("a").value=ui.a||all[Math.min(1,all.length-1)]?.memory_name;$("b").value=ui.b||all[0]?.memory_name;
 let latest=0;
 const draw=async()=>{const turn=++latest;ui.a=$("a").value;ui.b=$("b").value;if(!all.length)return;
  const [a,b]=await Promise.all([ui.a,ui.b].map(n=>get("/api/memory?name="+encodeURIComponent(n))));if(turn!=latest)return;
  const section=(title,x,y)=>{let rows=[...new Set([...Object.keys(x),...Object.keys(y)])].map(k=>[k,x[k]===undefined?"not present":x[k],y[k]===undefined?"not present":y[k]]);
   if($("diff").checked)rows=rows.filter(r=>JSON.stringify(r[1])!==JSON.stringify(r[2]));
   return `<h2>${title}</h2>${rows.length?table(["Item","A","B"],rows):'<p class="mute">No differences.</p>'}`};
  const basic=m=>({"model kind":m.kind,"data size":size(m.x_shape),saved:m.created_at,"scikit-learn":m.sklearn_version,...m.facts});
  const prep=m=>Object.fromEntries(m.preparation.flatMap(r=>[[r[0]+": fill value",r[1]],[r[0]+": average",r[2]],[r[0]+": spread",r[3]]]));
  const flat=m=>Object.fromEntries(m.weights.flatMap(w=>w.items.map(([k,v])=>[w.title+": "+k,num(v)])));
  const titles=[...new Set([...a.charts,...b.charts].map(c=>c.title))];
  const chart=(m,t,side)=>{const c=m.charts.find(c=>c.title==t);return c?bars({title:side+": "+t,items:c.items}):`<div class="box">${side}: no “${esc(t)}” column</div>`};
  $("cmp").innerHTML=section("Overview",basic(a),basic(b))+section("Settings",a.settings,b.settings)+section("Data preparation",prep(a),prep(b))+section("Weights (up to 25 per model)",flat(a),flat(b))+
   `<h2>Training data</h2><p class="mute">Bar lengths are relative within each chart, and ranges can differ between A and B.</p><div class="grid">${titles.map(t=>chart(a,t,"A")+chart(b,t,"B")).join("")}</div>`};
 const run=()=>draw().catch(e=>$("cmp").textContent=e.message);
 $("a").onchange=$("b").onchange=$("diff").onchange=run;if(all.length)versus();run()}
async function cleanupPage(){
 const [all,mode]=await Promise.all([get("/api/memories"),get("/api/mode")]);
 app.innerHTML=`<a href="#">Back to all memories</a><h1>Cleanup</h1>${mode.allow_delete?'<p>A full backup is saved next to the database before anything is deleted. Deleting can change which model load_model picks.</p>':'<p class="warn">Deleting is off. Restart the dashboard with --allow-delete to turn it on.</p>'}
 ${table(["","Model","Saved","Size (KB)"],[]).replace("</table>",all.map((m,i)=>`<tr><td><input type="checkbox" class="pick" data-i="${i}" style="width:auto" aria-label="Select ${esc(m.memory_name)}"></td><td>${esc(m.kind)}<br><small>${esc(m.memory_name)}</small></td><td>${esc(m.created_at||"unknown")}</td><td>${m.kb.toFixed(1)}</td></tr>`).join("")+"</table>")}
 <p><button class="btn" id="dupes">Select older duplicates (${all.filter(m=>m.older_copy).length})</button> <span class="mute">Same model key and identical data. Their settings may still differ, so check before deleting.</span></p><p id="total" aria-live="polite"></p><p><label>Type DELETE to confirm <input id="word" autocomplete="off"></label></p><button class="btn" id="go" disabled>Delete selected</button><div id="out" aria-live="polite"></div>`;
 const $=id=>document.getElementById(id),picked=()=>[...app.querySelectorAll(".pick:checked")].map(c=>all[c.dataset.i]);
 const update=()=>{const p=picked();$("total").textContent=`${p.length} selected, ${p.reduce((s,m)=>s+m.kb,0).toFixed(1)} KB of samples and forests`;$("go").disabled=!(mode.allow_delete&&p.length&&$("word").value=="DELETE")};
 app.oninput=update;update();
 $("dupes").onclick=()=>{app.querySelectorAll(".pick").forEach(c=>c.checked=!!all[c.dataset.i].older_copy);update()};
 $("go").onclick=async()=>{$("go").disabled=true;
  try{const r=await fetch("/api/delete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({names:picked().map(m=>m.memory_name),confirm:$("word").value})}),d=await r.json();
   if(!r.ok)throw Error(d.error);
   app.innerHTML=`<a href="#">Back to all memories</a><h1>Done</h1><p>Deleted ${d.deleted} model(s). Backup: ${esc(d.backup)}</p><p class="warn">${esc(d.note)}</p>`;healthCount()}
  catch(e){$("out").textContent=e.message}}}
async function historyPage(){
 const all=await get("/api/history");
 app.innerHTML=`<h1>Load history</h1><p class="mute">The newest 500 <code>load_model</code> calls. Reload the page to see new ones.</p><p><label>Status <select id="st"><option value="">All</option>${[...new Set(all.map(h=>h.status))].map(s=>`<option>${esc(s)}</option>`).join("")}</select></label></p><div id="hist"></div>`;
 const st=document.getElementById("st"),link=n=>n?`<a href="#${encodeURIComponent(n)}">${esc(n)}</a>`:"none";
 const draw=()=>{const rows=all.filter(h=>!st.value||h.status==st.value);
  document.getElementById("hist").innerHTML=rows.length?`<div class="scroll"><table><tr>${["Time","Model","Status","Chosen memory","Closest memory","Similarity"].map(t=>`<th>${t}</th>`).join("")}</tr>${rows.map(h=>`<tr><td>${esc(h.loaded_at)}</td><td>${esc(h.model_name)}<br><small class="mute">${esc(h.model_key)}</small></td><td class="${h.status=="loaded"?"":"warn"}" title="${esc(h.detail||"")}">${esc(h.status)}</td><td>${link(h.chosen_memory)}</td><td>${link(h.closest_memory)}</td><td>${h.similarity===null?"not scored":(h.similarity*100).toFixed(1)+"%"}</td></tr>`).join("")}</table></div>`:'<p class="mute">No loads recorded yet.</p>'};
 st.onchange=draw;draw()}
function healthCount(){get("/api/health").then(h=>{const n=h.filter(m=>m.issues.length).length;document.getElementById("hl").textContent="Health check"+(n?` (${n})`:"")}).catch(()=>{})}
function route(){app.oninput=null;const n=location.hash.slice(1);
  document.querySelectorAll("nav a").forEach(a=>a.getAttribute("href").slice(1)==n?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));(n=="!history"?historyPage():n=="!compare"?comparePage():n=="!cleanup"?cleanupPage():n=="!check"?checkPage():n=="!health"?healthPage():n?memory(decodeURIComponent(n)):library()).catch(e=>app.innerHTML=`<a href="#">Back</a><p class="warn">${esc(e.message)}</p>`);scrollTo(0,0)}
const still=matchMedia("(prefers-reduced-motion:reduce)").matches;
function starMap(stats){
 const map=document.createElement("div");map.className="map";stats.after(map);
 map.innerHTML="<p>Comparing stored samples…</p>";
 get("/api/map").then(({nodes,links})=>{
  const placed=nodes.some(n=>n.x!==null);
  const hint=placed?"Closer lights learned from more similar data. A line means 90% or more, same model key. Separate clusters have different column counts.":"Similarity is unavailable, so lights are in list order.";
  map.innerHTML=`<p>${hint}</p>`;const label=map.firstChild;
  nodes.forEach((m,i)=>{if(m.x===null){const r=Math.sqrt((i+.5)/nodes.length),a=i*2.39996;m.x=50+44*r*Math.cos(a);m.y=46+36*r*Math.sin(a)}});
  map.insertAdjacentHTML("beforeend",`<svg width="100%" height="100%" style="position:absolute;inset:0">${links.map(([i,j,s])=>`<line x1="${nodes[i].x}%" y1="${nodes[i].y}%" x2="${nodes[j].x}%" y2="${nodes[j].y}%" stroke="#dfe3ff" stroke-opacity=".45"><title>${s}% similar</title></line>`).join("")}</svg>`);
  nodes.forEach(m=>{const b=document.createElement("button"),d=12+Math.min(22,Math.sqrt(dims(m.x_shape)[0])/2);
   b.className="orb";b.dataset.fam=family(m);b.classList.toggle("dim",!!ui.family&&b.dataset.fam!=ui.family);
   b.setAttribute("aria-label",m.kind+" "+m.name);
   b.style.cssText=`--c:${hue(family(m))};width:${d}px;height:${d}px;left:${m.x}%;top:${m.y}%;animation:none`;
   b.onmouseenter=b.onfocus=()=>label.textContent=`${m.kind}: ${m.name}`;b.onmouseleave=b.onblur=()=>label.textContent=hint;
   b.onclick=()=>location.hash=encodeURIComponent(m.name);map.appendChild(b)})}).catch(e=>map.innerHTML=`<p>${esc(e.message)}</p>`)}
function countUp(el){const end=parseFloat(el.textContent),dp=(el.textContent.split(".")[1]||"").length,t0=performance.now();
 const step=t=>{const k=Math.min(1,(t-t0)/900);el.textContent=(end*(1-(1-k)**3)).toFixed(dp);if(k<1)requestAnimationFrame(step)};requestAnimationFrame(step)}
let timer;
new MutationObserver(()=>{
 const stats=app.querySelector(".stats:not([data-fx])");
 if(stats){stats.dataset.fx=1;if(!still)stats.querySelectorAll("b").forEach(countUp);starMap(stats)}
 app.querySelectorAll(".orb").forEach(o=>o.classList.toggle("dim",!!ui.family&&o.dataset.fam!=ui.family));
 const h=app.querySelector("h1:not([data-fx])");
 if(h){h.dataset.fx=1;app.classList.add("fresh");[...app.children,...app.querySelectorAll(".mem,.box")].forEach((e,i)=>e.style.setProperty("--i",Math.min(i,12)));
  clearTimeout(timer);timer=setTimeout(()=>app.classList.remove("fresh"),1400)}
}).observe(app,{childList:true,subtree:true});
function setTheme(pixel){document.getElementById("px").media=pixel?"all":"not all";document.getElementById("theme").textContent=pixel?"Classic look":"Pixel look"}
let pixel=true;try{pixel=localStorage.getItem("theme")!="classic"}catch(e){}
setTheme(pixel);
document.getElementById("theme").onclick=()=>{pixel=!pixel;setTheme(pixel);try{localStorage.setItem("theme",pixel?"pixel":"classic")}catch(e){}};
onhashchange=route;route();healthCount()
</script></html>"""
 
 
def new_engine():
    from AbstractIntegratedModule.pipeline_assembly import PipelineAssembly
    return PipelineAssembly()
 
 
def class_name(p):
    """The built-in class a stored record came from, or None."""
    k = p.get("kind")
    if "sha256" in p:
        return None
    if k == "logreg":
        return "LogisticRegression"
    if k == "linear_regression":
        return "Ridge" if "alpha" in p.get("hyper", {}) else "LinearRegression"
    if k in ("SGDClassifier", "SGDRegressor", "TransformedTargetRegressor"):
        return k
    if "coefs" in p and "activation" in p:
        return "MLPClassifier"
    return None
 
 
def rebuild(row):
    """(engine, spec, model, stored params) for a memory that needs no unpickling."""
    p = json.loads(row["params"])
    name = class_name(p)
    if not name:
        raise ValueError("Forests and custom models cannot be scored here, because that needs unpickling or your code.")
    m = new_engine()
    cls = (getattr(sklearn.linear_model, name, None) or getattr(sklearn.neural_network, name, None)
           or getattr(sklearn.compose, name))
    m._REGISTRY.clear()
    if name == "TransformedTargetRegressor":      # its restore looks up the inner model by key
        inner = class_name(p["inner"])
        m.register(getattr(sklearn.linear_model, inner, None) or getattr(sklearn.neural_network, inner),
                   p["inner_key"])
    m.register(cls, "score")
    spec = m._REGISTRY["score"]
    model = spec.restore(p, None)
    if model is None:
        raise ValueError("Your restore function could not rebuild this model.")
    return m, spec, model, p


def predict_one(row, values):
    """Predict one typed row; for linear models also say what each input added."""
    m, spec, model, p = rebuild(row)
    names = columns(p)
    ct = p.get("column_transformer")
    text = set()
    for part in (ct or {}).get("parts", []):
        if part["role"] == "cat":
            text.update(c for c, v in zip(part["columns"], part["categories"]) if any(isinstance(i, str) for i in v))
    one = {}
    for name in names:
        v = str(values.get(str(name), "")).strip()
        try:
            one[name] = np.nan if not v else v if name in text else float(v)
        except ValueError:
            raise ValueError(f"{name} needs a number, not {v!r}")
    x = pd.DataFrame([one], columns=names)
    imputer = scaler = None
    if ct:
        imputer = m._ct_from_dict(ct)
    else:
        if not p.get("feature_names"):
            x = x.to_numpy()
        if spec.needs_preproc:
            imputer, scaler = m._preproc_from_dict(p)
    pipe = m.build_pipeline(model, imputer, scaler)
    pred = np.asarray(pipe.predict(x)).ravel()
    out = {"prediction": pred.tolist()[0] if len(pred) == 1 else ", ".join(f"{v:.4g}" for v in pred),
           "chances": [], "parts": None, "note": ""}
    if hasattr(pipe, "predict_proba"):
        try:
            out["chances"] = [[str(c), float(v)] for c, v in zip(pipe.classes_, pipe.predict_proba(x)[0])]
        except AttributeError:
            pass
    q = p.get("inner", p)
    if "coef" in q:
        z = x
        for step in (imputer, scaler):
            if step is not None:
                z = step.transform(z)
        z = np.asarray(z.toarray() if hasattr(z, "toarray") else z, dtype=float)[0]
        coef = np.atleast_2d(np.array(q["coef"], dtype=float))
        classes = q.get("classes")
        k, title = 0, "What each input added to the prediction"
        if classes and len(coef) == 1:
            title = f"Push toward “{classes[1]}” (negative pushes toward “{classes[0]}”)"
        elif classes:
            k = [str(c) for c in classes].index(str(out["prediction"]))
            title = f"Push toward “{out['prediction']}”"
        if len(z) == coef.shape[1] and (classes or len(coef) == 1):
            labels = features(p)
            if len(labels) != len(z):
                labels = [f"Input {i + 1}" for i in range(len(z))]
            parts = sorted(zip(labels, (coef[k] * z).tolist()), key=lambda i: -abs(i[1]))[:25]
            out["parts"] = {"title": title, "items": parts}
            out["note"] = "Measured from the model's baseline (intercept), which is not shown."
            if "inner" in p:
                out["note"] += " Values are on the transformed target scale."
    return out


def new_helper():
    from AbstractIntegratedModule.pipeline_assembly import PredictionHelper
    return PredictionHelper
    
    
def predict_batch(row, df, names=None):
    helper = new_helper()
    m, spec, model, p = rebuild(row)
    cols = columns(p)
    ct = p.get("column_transformer")
    if set(map(str, cols)) <= set(df.columns):
        x = df[[str(c) for c in cols]].copy()
        x.columns = cols
    elif p.get("feature_names") or ct or df.shape[1] != len(cols):
        raise ValueError(f"The CSV needs these columns: {cols}")
    else:
        x = df.copy()
    if not 0 < len(x) <= 20000:
        raise ValueError("The CSV needs between 1 and 20,000 rows.")
    imputer = scaler = None
    if ct:
        imputer = m._ct_from_dict(ct)
    else:
        x = x.apply(pd.to_numeric)
        if not p.get("feature_names"):
            x = x.to_numpy()
        if spec.needs_preproc:
            imputer, scaler = m._preproc_from_dict(p)
    pipe = m.build_pipeline(model, imputer, scaler)
    
    if hasattr(pipe, "predict_proba") and hasattr(pipe, "classes_"):
        out = helper.explain_predictions(pipe, x, names or None, top_k=3)
        return {"classes": [str(c) for c in pipe.classes_], "rows": [
            [i + 1, r["name"], r["confidence"], ", ".join(f"{n} {v:.1%}" for n, v in r["ranking"])]
            for i, r in enumerate(out)]}
    pred = np.asarray(pipe.predict(x))
    return {"classes": [], "rows": [
        [i + 1, ", ".join(map(str, np.atleast_1d(v).tolist())), None, ""] for i, v in enumerate(pred)]}


def score(row, req):
    m, spec, model, p = rebuild(row)
    df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
    target = req["target"]
    df = df.dropna(subset=[target])
    x, y = df.drop(columns=[target]), df[target]
    imputer = scaler = None
    ct = p.get("column_transformer")
    if ct:
        if set(ct["input_columns"]) - set(x.columns):
            raise ValueError(f"The CSV needs these columns: {ct['input_columns']}")
        x, imputer = x[ct["input_columns"]], m._ct_from_dict(ct)
    else:
        names = p.get("feature_names")
        if names:
            if set(names) - set(x.columns):
                raise ValueError(f"The CSV needs these columns: {names}")
            x = x[names]
        elif x.shape[1] != len(p.get("imputer_statistics", [])):
            raise ValueError(f"The model expects {len(p.get('imputer_statistics', []))} input columns.")
        else:
            x = x.to_numpy()
        if spec.needs_preproc:
            imputer, scaler = m._preproc_from_dict(p)
    pred = np.asarray(m.build_pipeline(model, imputer, scaler).predict(x))
    if pred.ndim > 1 and pred.shape[1] > 1:
        raise ValueError("Models with several targets are not supported yet.")
    pred = pred.ravel()
    fp = row.get("data_fingerprint")
    out = {"rows": len(y), "same_data": bool(fp) and m._fingerprint(df.drop(columns=[target]), df[target]) == fp}
    classes = p.get("classes") or (p.get("inner") or {}).get("classes")
    if classes:
        cast = str if isinstance(classes[0], str) else float
        true, pred = [cast(v) for v in y], [cast(v) for v in pred]
        labels = sorted(set(true) | set(pred))
        common = max(true.count(v) for v in set(true)) / len(true)
        out["measures"] = [["Correct answers (accuracy)", metrics.accuracy_score(true, pred)],
                           ["Always guessing the most common answer would get", common],
                           ["Balanced accuracy", metrics.balanced_accuracy_score(true, pred)],
                           ["F1, averaged over answers", metrics.f1_score(true, pred, average="macro")]]
        out["labels"] = labels
        out["matrix"] = metrics.confusion_matrix(true, pred, labels=labels).tolist()
    else:
        y = y.to_numpy(float)
        out["measures"] = [["R² (1 is perfect, 0 is no better than the average)", metrics.r2_score(y, pred)],
                           ["Typical error (mean absolute)", metrics.mean_absolute_error(y, pred)],
                           ["Error if always guessing this data's average", float(np.abs(y - y.mean()).mean())],
                           ["Root mean squared error", float(np.sqrt(metrics.mean_squared_error(y, pred)))]]
    return out
    
    
 
class MemoryHealthHandler():
    def __init__(self):
        self.METHODS = {"_fingerprint", "_impute_median", "_to_array", "_factorize", "_finite_problem", "_cols_of",
               "_stored_cols", "_joint", "data_similarity", "_best_by_similarity", "get_database_path",
               "_blob_secret", "_sign_blob", "_blob_untrusted_reason"}
    
    
    def load_matcher(self, db):
        from AbstractIntegratedModule import PipelineAssembly
        m = PipelineAssembly()
        missing = [n for n in self.METHODS if not hasattr(m, n)]
        if missing:
            raise RuntimeError(f"Please upgrade AbstractIntegratedModule. Missing: {sorted(missing)}")
        m.db_path, m._blob_key, m.trust_blobs = db, None, False
        return m
    
    
    @staticmethod
    def answer(status, title, advice, **extra):
        return dict(status=status, title=title, advice=advice, **extra)
    
    
    @staticmethod
    def diagnose(m, rows, req, version):
        """Follows the order of checks in PipelineAssembly._load_model."""
        df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
        key, target = req.get("key"), req.get("target")
        rows = [r for r in rows if r["model_type"] == key]        # newest first
        if not rows:
            return MemoryHealthHandler.answer("no_memory", "No saved model of this kind", "Save one first with save_model.")
        blob_model = "sha256" in json.loads(rows[0]["params"])
        anomaly = blob_model and json.loads(rows[0]["params"]).get("classes") is None
        if anomaly:
            x, y = df.drop(columns=[target] if target in df else []), np.zeros(len(df))
        elif target in df:
            x, y = df.drop(columns=[target]), df[target]
        else:
            return MemoryHealthHandler.answer("need_target", "Choose the target column", "Pick the column the model predicts.")
        x_c, y_c = m._impute_median(x), m._impute_median(y)
        problem = m._finite_problem("x", x_c) or m._finite_problem("y", y_c)
        if problem:
            return MemoryHealthHandler.answer("invalid_data", "The data has values that cannot be used", problem)
        want = (m._cols_of(x_c.shape), m._cols_of(y_c.shape))
        same = [r for r in rows if (m._stored_cols(r["x_shape"]), m._stored_cols(r["y_shape"])) == want]
        if not same:
            seen = sorted({m._stored_cols(r["x_shape"]) for r in rows}, key=str)
            return MemoryHealthHandler.answer("no_memory", "The number of columns does not match",
                          f"Your data has {want[0]} input columns. Saved models of this kind have: {seen}.")
        usable = [r for r in same if not (blob_model and r.get("sklearn_version") != version)]
        if not usable:
            return MemoryHealthHandler.answer("version_mismatch", "Saved with a different scikit-learn version",
                          f"This dashboard has {version}. Install the saved version, or pass allow_version_mismatch=True.")
        fp = m._fingerprint(x, y)
        best = next((r for r in usable if r.get("data_fingerprint") == fp), None)
        exact, score = best is not None, 1.0
        if not exact:
            score, found = m._best_by_similarity(
                [(r.get("model_sample"), r["memory_name"], r["params"], r.get("sklearn_version"),
                  r.get("data_fingerprint")) for r in usable], x_c, y_c)
            best = next((r for r in usable if found and r["memory_name"] == found[0]), None)
        if best is None:
            return MemoryHealthHandler.answer("below_threshold", "No stored sample could be compared", "Run the health check.")
        extra = dict(name=best["memory_name"], similarity=round(score * 100, 1))
        strict_exact = req.get("require_exact", True)
        if not exact and strict_exact:
            return MemoryHealthHandler.answer("no_exact_match", "The data is not identical to any saved model",
                          "Even one changed value, row order or column order counts. A CSV export can also round numbers. "
                          "To accept similar data, use require_exact=False.", **extra)
        if not exact and score < float(req.get("threshold", 0.9)):
            return MemoryHealthHandler.answer("below_threshold", "The closest model was trained on data that is too different",
                          "Train and save a new model for this data.", **extra)
        p = json.loads(best["params"])
        if blob_model and best.get("model_blob") is not None:
            why = m._blob_untrusted_reason(best["model_blob"], best["memory_name"], key, p)
            if why:
                return MemoryHealthHandler.answer("untrusted_blob", "The saved forest cannot be verified", why, **extra)
        need = (p.get("column_transformer") or {}).get("input_columns")
        if need and list(x.columns) != need:
            return MemoryHealthHandler.answer("restore_failed", "Column names or order differ", f"This model expects: {need}", **extra)
        return MemoryHealthHandler.answer("loaded", "This model should load",
                      "The data is identical." if exact else "The data is similar enough, but not identical.", **extra)
    
    
    @staticmethod
    def rank(m, rows, req, version):
        """Every saved model under this key, scored the way load_model scores it."""
        df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
        rows = [r for r in rows if r["model_type"] == req.get("key")]
        if not rows:
            return []
        target = req.get("target")
        first = json.loads(rows[0]["params"])
        if "sha256" in first and first.get("classes") is None:     # isolation forest
            x, y = df.drop(columns=[target] if target in df else []), np.zeros(len(df))
        elif target in df:
            x, y = df.drop(columns=[target]), df[target]
        else:
            return []
        x_c, y_c = m._impute_median(x), m._impute_median(y)
        if m._finite_problem("x", x_c) or m._finite_problem("y", y_c):
            return []
        want = (m._cols_of(x_c.shape), m._cols_of(y_c.shape))
        fp, out = m._fingerprint(x, y), []
        for r in rows:
            item = dict(name=r["memory_name"], saved=r.get("created_at"), similarity=None, exact=False, skip=None)
            out.append(item)
            have = (m._stored_cols(r["x_shape"]), m._stored_cols(r["y_shape"]))
            if have != want:
                item["skip"] = f"Column count differs ({have[0]} inputs)"
                continue
            if "sha256" in json.loads(r["params"]) and r.get("sklearn_version") != version:
                item["skip"] = "Other scikit-learn version"
            item["exact"] = r.get("data_fingerprint") == fp
            try:
                with np.load(io.BytesIO(r["model_sample"]), allow_pickle=False) as d:
                    item["similarity"] = 1.0 if item["exact"] else m.data_similarity(x_c, y_c, d["x"], d["y"])
            except Exception:
                item["skip"] = "Sample cannot be compared"
        # load_model order: usable first, exact match, then similarity; ties keep the newest
        out.sort(key=lambda i: (i["skip"] is not None, not i["exact"], -(i["similarity"] or 0)))
        return out


    @staticmethod
    def health(m, rows, version):
        out = []
        for r in rows:
            issues = []
            try:
                p = json.loads(r["params"])
                forest = "sha256" in p
                if not r.get("data_fingerprint"):
                    issues.append("No data ID, so an exact match is impossible. Save it again.")
                try:
                    with np.load(io.BytesIO(r["model_sample"]), allow_pickle=False) as d:
                        if len(d["x"]) < 10 or len(d["y"]) < 10:
                            issues.append("Fewer than 10 sample rows, so similarity matching cannot succeed.")
                except Exception:
                    issues.append("The data sample is missing or damaged, so similarity matching will skip it.")
                if version and r.get("sklearn_version") != version:
                    issues.append(f"Saved with scikit-learn {r.get('sklearn_version')}, this computer has {version}. "
                                  + ("Loading skips this forest by default." if forest else "It loads with a warning."))
                if forest:
                    blob = r.get("model_blob")
                    if blob is None:
                        issues.append("The saved forest is missing.")
                    elif hashlib.sha256(blob).hexdigest() != p["sha256"]:
                        issues.append("The saved forest is damaged or was changed (checksum differs).")
                    else:
                        why = m._blob_untrusted_reason(blob, r["memory_name"], r["model_type"], p)
                        if why:
                            issues.append(why)
            except Exception as e:
                issues.append(f"The record cannot be read: {e}")
            out.append(dict(name=r["memory_name"], issues=issues))
        return sorted(out, key=lambda x: -len(x["issues"]))
     
     
 
 
def query(sql, args=()):
    conn = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()
 
 
def check_layout():
    have = {r["name"] for r in query("PRAGMA table_info(model_memory)")}
    if not {"memory_name", "params"} <= have:
        raise SystemExit("This file has no PipelineAssembly 'model_memory' table "
                         f"(columns found: {sorted(have) or 'none'}).")
 
 
def kind_of(p):
    """Identify the model from what was stored, not from the user-chosen key."""
    k = p.get("kind")
    names = {"logreg": "Logistic regression", "linear_regression": "Linear or Ridge regression",
             "SGDClassifier": "SGD classifier", "SGDRegressor": "SGD regressor"}
    if k == "TransformedTargetRegressor":
        return kind_of(p["inner"]) + " with a transformed target"
    if k in names:
        return names[k]
    if "coefs" in p and "activation" in p:
        return "Neural network (MLP)"
    if "sha256" in p:
        return "Isolation forest" if p.get("classes") is None else "Random forest"
    return "Custom model"
 
 
def columns(p):
    ct = p.get("column_transformer")
    if ct:
        return ct["input_columns"]
    n = len(p.get("imputer_statistics") or []) or p.get("n_features") or 0
    return p.get("feature_names") or [f"Column {i + 1}" for i in range(n)]
 
 
def features(p):
    """Names of the model's inputs, in the order of its weights."""
    ct = p.get("column_transformer")
    if not ct:
        return columns(p)
    out = []
    for part in ct["parts"]:
        if part["role"] == "num":
            out += part["columns"]
            continue
        for col, cats in zip(part["columns"], part["categories"]):
            drop = part.get("drop") == "first" or (part.get("drop") == "if_binary" and len(cats) == 2)
            out += [f"{col} = {'(missing)' if c is None else c}" for c in cats[int(drop):]]
    return out
 
 
def preparation(p):
    rows, ct = [], p.get("column_transformer")
    if ct:
        for part in ct["parts"]:
            if part["role"] == "num":
                rows += zip(part["columns"], part["imputer"]["statistics"],
                            part["scaler"]["mean"], part["scaler"]["scale"])
            else:
                rows += [(c, "one column per category: " + ", ".join(map(str, v)), None, None)
                         for c, v in zip(part["columns"], part["categories"])]
    elif "imputer_statistics" in p:
        rows = zip(columns(p), p["imputer_statistics"], p["scaler_mean"], p["scaler_scale"])
    return [list(r) for r in rows]
 
 
def weights(p):
    q = p.get("inner", p)
    if "coef" not in q:
        return []
    coef = np.atleast_2d(np.array(q["coef"], dtype=float))
    names, classes = features(p), q.get("classes")
    if len(names) != coef.shape[1]:
        names = [f"Input {i + 1}" for i in range(coef.shape[1])]
    if classes and len(coef) == 1:
        titles = [f"Positive pushes toward “{classes[1]}”, negative toward “{classes[0]}”"]
    elif classes:
        titles = [f"Weights for “{c}”" for c in classes]
    else:
        titles = [f"Target {i + 1}" if len(coef) > 1 else "Effect on the prediction" for i in range(len(coef))]
    return [{"title": t, "items": sorted(zip(names, row.tolist()), key=lambda x: -abs(x[1]))[:25]}
            for t, row in zip(titles, coef)]
 
 
def distribution(name, values, labels=None):
    values = values[np.isfinite(values)]
    distinct, counts = np.unique(values, return_counts=True)
    if len(distinct) <= 12:
        text = [str(labels[int(v)]) if labels and v == int(v) and 0 <= v < len(labels) else f"{v:g}"
                for v in distinct]
    else:
        counts, edges = np.histogram(values, bins=12)
        text = [f"{a:.3g} to {b:.3g}" for a, b in zip(edges, edges[1:])]
    return {"title": name, "items": list(zip(text, counts.tolist()))}
 
 
def charts(sample, p):
    if not sample:
        return [], 0
    with np.load(io.BytesIO(sample), allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    cats = {}
    for part in (p.get("column_transformer") or {}).get("parts", []):
        if part["role"] == "cat":
            cats.update(zip(part["columns"], part["categories"]))
    classes = p.get("classes")
    if not (classes and isinstance(classes[0], str)):
        classes = None
    out = []
    if p.get("classes") is not None or "sha256" not in p:   # an isolation forest has a placeholder target
        out = [distribution("Target (what it predicts)" if y.shape[1] == 1 else f"Target {i + 1}", y[:, i], classes)
               for i in range(y.shape[1])]
    names = columns(p)
    for i in range(min(x.shape[1], 30)):
        name = names[i] if i < len(names) else f"Column {i + 1}"
        out.append(distribution(name, x[:, i], cats.get(name)))
    return out, len(x)
 
 
def drift_file():
    return DB.with_name(DB.name + ".drift.json")


def drift_log():
    try:
        return json.loads(drift_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def drift_alert(row, log):
    """The warning from the last drift check, unless the memory has been saved again since."""
    d = log.get(row["memory_name"])
    if not d or not d["drifted"] or d["data_id"] != row.get("data_fingerprint"):
        return None
    return f"Data drift in {', '.join(d['drifted'][:5])} (checked {d['checked']}, file {d['file']})"


def check_drift(row, df, filename, record=True):
    """Compare new input data with the stored training sample, column by column, and record the result."""
    p = json.loads(row["params"])
    with np.load(io.BytesIO(row["model_sample"]), allow_pickle=False) as d:
        x = d["x"].reshape(len(d["x"]), -1)
    names = columns(p)
    if len(names) != x.shape[1]:
        names = [f"Column {i + 1}" for i in range(x.shape[1])]
    if set(map(str, names)) <= set(df.columns):
        df = df[[str(n) for n in names]]
    elif p.get("feature_names") or p.get("column_transformer") or df.shape[1] != len(names):
        raise ValueError(f"The CSV needs these columns: {names}")
    if len(df) < 30 or len(x) < 30:
        raise ValueError("A drift check needs at least 30 rows, both in the CSV and in the stored sample.")
    cats = {}
    for part in (p.get("column_transformer") or {}).get("parts", []):
        if part["role"] == "cat":
            cats.update(zip(part["columns"], part["categories"]))
    floor = 2.5 * math.sqrt(1 / len(x) + 1 / len(df))       # sampling noise, as in data_similarity
    out = []
    for i, name in enumerate(names):
        old, new = x[:, i], df.iloc[:, i]
        missing = f"{new.isna().mean():.1%}"
        labels = [c for c in cats.get(name, []) if c is not None]
        score, note = None, ""
        if labels and isinstance(labels[0], str):            # text categories: compare shares
            then = pd.Series([labels[int(v)] if 0 <= v < len(labels) else None for v in old]).dropna()
            now = new.dropna().astype(str)
            a, b = then.value_counts(normalize=True), now.value_counts(normalize=True)
            score = float(a.subtract(b, fill_value=0).abs().sum() / 2)
            unseen = sorted(set(b.index) - set(labels))
            note = f"New values: {', '.join(unseen[:5])}" if unseen else "Share of rows that changed category"
            high, low = score > max(0.15, floor / 2) or bool(unseen), score > 0.08
        else:
            values = pd.to_numeric(new, errors="coerce")
            if values.notna().sum() == 0 or (values.isna() & new.notna()).any():
                out.append([name, "not checked", "Text or unreadable values", missing])
                continue
            values = values.fillna(values.median()).to_numpy(float)
            sd = math.sqrt((old.var() + values.var()) / 2)
            distance = wasserstein_distance(old, values)
            shift = 0.0 if distance <= 1e-12 else distance / sd if sd > 1e-12 else 10.0
            score = max(0.0, shift - floor)
            note = f"Average {old.mean():.4g} then, {values.mean():.4g} now"
            high, low = score > 0.25, score > 0.1
        out.append([name, "DRIFTED" if high else "watch" if low else "stable", note, missing])
    drifted = [str(r[0]) for r in out if r[1] == "DRIFTED"]
    if not record:
        return {"columns": out}
    log = drift_log()
    log[row["memory_name"]] = dict(checked=f"{datetime.now():%Y-%m-%d %H:%M}", file=filename,
                                   drifted=drifted, data_id=row.get("data_fingerprint"), columns=out, rows=len(df))
    temp = drift_file().with_suffix(".tmp")
    temp.write_text(json.dumps(log, indent=1), encoding="utf-8")
    os.replace(temp, drift_file())
    return {"columns": out, "drifted": drifted, "rows": len(df),
            "unchecked": sum(r[1] == "not checked" for r in out)}


def load_history(limit=500):
    path = DB.with_name(DB.name + ".history.db")
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM load_history ORDER BY rowid DESC LIMIT ?", (limit,))]


SCORE_LOCK = threading.Lock()      # Compare scores two memories at the same time


def score_log():
    path = DB.with_name(DB.name + ".scores.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def record_score(row, result, filename, csv):
    """Keep the newest 100 test results of a memory and return them."""
    path = DB.with_name(DB.name + ".scores.json")
    with SCORE_LOCK:
        log = score_log()             # a damaged file raises here, so it is never overwritten
        runs = log.setdefault(row["memory_name"], [])
        runs.append(dict(
            tested=f"{datetime.now():%Y-%m-%d %H:%M}", file=filename, rows=result["rows"],
            test_id=hashlib.sha256(csv.encode()).hexdigest()[:8],
            model_id=hashlib.sha256(row["params"].encode()).hexdigest()[:8],
            same_data=bool(result.get("same_data")), measures=result["measures"]))
        del runs[:-100]
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(log, default=float), encoding="utf-8")
        os.replace(temp, path)
    return runs


def installed_sklearn():
    try:
        return metadata.version("scikit-learn")
    except metadata.PackageNotFoundError:
        return None
 
 
def summary(row):
    out = {k: row.get(k) for k in ("memory_name", "model_type", "x_shape", "y_shape",
                                   "created_at", "sklearn_version")}
    try:
        out["kind"] = kind_of(json.loads(row["params"]))
    except Exception:
        out["kind"] = "Unreadable record"
    now = installed_sklearn()
    out["warning"] = (f"Saved with scikit-learn {out['sklearn_version']}, but {now} is installed here"
                      if now and out["sklearn_version"] and now != out["sklearn_version"] else None)
    return out
 
def snippet(cls, model_type, p):
    key, inner, extra = model_type.split(":")[0], "", ""
    like = repr(key)
    if cls == "TransformedTargetRegressor":
        name = {"logreg": "LogisticRegression", "SGDRegressor": "SGDRegressor"}.get(p["inner"].get("kind"))
        if "coefs" in p["inner"]:
            return None
        name = name or ("Ridge" if "alpha" in p["inner"].get("hyper", {}) else "LinearRegression")
        if p["inner"].get("kind") == "SGDRegressor":
            name = "SGDRegressor"
        inner = f"from sklearn.linear_model import {name}\nengine.register({name}, {p['inner_key']!r})\n"
        # this model is found by an instance, because the key depends on what it wraps
        if model_type.endswith("/log1p"):
            extra, target_arg = "import numpy as np\n", "func=np.log1p, inverse_func=np.expm1"
        else:
            extra, target_arg = "from sklearn.preprocessing import StandardScaler\n", "transformer=StandardScaler()"
        like = f"{cls}(regressor={name}(), {target_arg})"
    module = {"MLPClassifier": "neural_network", "RandomForestClassifier": "ensemble", "IsolationForest": "ensemble",
              "TransformedTargetRegressor": "compose"}.get(cls, "linear_model")
    target = "" if cls == "IsolationForest" else ", y"
    return f"""{extra}from sklearn.{module} import {cls}
from AbstractIntegratedModule import PipelineAssembly
 
engine = PipelineAssembly()
engine.init_db({str(DB)!r}).close()   # may upgrade an older database file
{inner}engine.register({cls}, {key!r})
 
# X{target}: your data. load_model picks the memory by matching data, not by name.
loaded = engine.load_model(X{target}, like={like})
print(engine.last_status, engine.last_match)
"""
 
def card(row):
    """Everything the main screen shows for one memory."""
    out = summary(row)
    out["drift"] = drift_alert(row, drift_log())
    out["warning"] = " | ".join(w for w in (out["drift"], out["warning"]) if w) or None
    out["kb"] = row.get("bytes", 0) / 1024
    try:
        p = json.loads(row["params"])
        q = p.get("inner", p)
        w = weights(p)
        out.update(columns=columns(p), classes=p.get("classes"), settings=q.get("hyper", {}),
                   top=w[0] if w else None, trees=p.get("n_estimators"),
                   layers=[len(p["coefs"][0]), *[len(b) for b in p["intercepts"]]] if "coefs" in p else None)
        if out["top"]:
            out["top"] = {"title": out["top"]["title"], "items": out["top"]["items"][:5]}
    except Exception:
        out.update(columns=[], classes=None, settings={}, top=None, trees=None, layers=None)
    return out
 
 
def detail(name):
    rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (name,))
    if not rows:
        raise KeyError("No memory has that name.")
    row = rows[0]
    p = json.loads(row["params"])
    out = summary(row)
    q = p.get("inner", p)
    facts = {"Data ID": (row.get("data_fingerprint") or "not recorded")[:12]}
    if p.get("classes"):
        facts["Possible answers"] = ", ".join(map(str, p["classes"]))
    if "coefs" in p:
        layers = [len(p["coefs"][0]), *[len(b) for b in p["intercepts"]]]
        facts["Network layers (inputs to outputs)"] = " → ".join(map(str, layers))
        facts["Training rounds"] = p.get("n_iter")
        facts["Final training error (loss)"] = p.get("loss")
    if "sha256" in p:
        facts["Trees"] = p.get("n_estimators")
        facts["Saved size (MB)"] = round(p.get("size_bytes", 0) / 1e6, 2)
    from_class = {"logreg": "LogisticRegression", "SGDClassifier": "SGDClassifier", "SGDRegressor": "SGDRegressor",
                  "TransformedTargetRegressor": "TransformedTargetRegressor"}.get(p.get("kind"))
    if p.get("kind") == "linear_regression":
        from_class = "Ridge" if "alpha" in p.get("hyper", {}) else "LinearRegression"
    elif "coefs" in p:
        from_class = "MLPClassifier"
    elif "sha256" in p:
        from_class = "IsolationForest" if p.get("classes") is None else "RandomForestClassifier"
    out["scorable"] = bool(from_class) and "sha256" not in p
    cats = {}
    for part in (p.get("column_transformer") or {}).get("parts", []):
        if part["role"] == "cat":
            cats.update(zip(part["columns"], part["categories"]))
    typical = {r[0]: r[1] for r in preparation(p) if r[0] not in cats}
    out["inputs"] = [dict(name=str(n), typical=typical.get(n),
                          choices=[str(c) for c in cats[n] if c is not None] if n in cats else None)
                     for n in columns(p)]
    last = drift_log().get(name)
    out["drift_check"] = last if last and last["data_id"] == row.get("data_fingerprint") else None
    try:
        out["scores"] = score_log().get(name, [])
    except ValueError:
        out["scores"] = []
    out["snippet"] = snippet(from_class, row["model_type"], p) if from_class else None
    out.update(facts=facts, settings=q.get("hyper", {}), preparation=preparation(p), weights=weights(p),
               raw=p)
    try:
        out["charts"], out["sample_rows"] = charts(row.get("model_sample"), p)
    except Exception as e:
        out["charts"], out["sample_rows"], out["chart_error"] = [], 0, str(e)
    return out
 
 
def similarity_map(limit=80):
    """2D positions so that models learned on similar data sit close together."""
    rows = all_rows()[:limit]
    try:
        matcher = checks()[1]
    except Exception:
        matcher = None
    nodes, groups, links = [], {}, []
    for r in rows:
        c = summary(r)
        nodes.append(dict(name=r["memory_name"], kind=c["kind"], x_shape=r.get("x_shape"), x=None, y=None))
        if matcher is None:
            continue
        try:
            with np.load(io.BytesIO(r["model_sample"]), allow_pickle=False) as d:
                x, y = d["x"], d["y"]
            key = (matcher._cols_of(x.shape), matcher._cols_of(y.shape))
            groups.setdefault(key, []).append((len(nodes) - 1, x, y, r["model_type"]))
        except Exception:
            pass
    for g, (key, items) in enumerate(sorted(groups.items())):
        n = len(items)
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                try:
                    sim = matcher.data_similarity(items[i][1], items[i][2], items[j][1], items[j][2])
                except Exception:
                    sim = 0.0
                dist[i, j] = dist[j, i] = 1 - sim
                if sim >= 0.9 and items[i][3] == items[j][3]:
                    links.append([items[i][0], items[j][0], round(sim * 100, 1)])
        # classical multidimensional scaling
        centre = np.eye(n) - 1 / n
        values, vectors = np.linalg.eigh(-0.5 * centre @ (dist ** 2) @ centre)
        xy = np.zeros((n, 2))
        for axis, k in enumerate(np.argsort(values)[::-1][:2]):
            xy[:, axis] = vectors[:, k] * np.sqrt(max(values[k], 0))
        xy /= max(np.abs(xy).max(), 0.5)
        width = 100 / len(groups)
        for i, (index, *_) in enumerate(items):
            a = i * 2.39996          # small offset so identical data does not hide a model
            nodes[index]["x"] = width * (g + 0.5 + 0.34 * xy[i, 0]) + 1.2 * math.cos(a)
            nodes[index]["y"] = 45 + 30 * xy[i, 1] + 4 * math.sin(a)
    return {"nodes": nodes, "links": links}


CACHE = {}


def cached(label, build):
    """Reuse a result until the database or the drift log changes on disk."""
    stamp = []
    for path in (DB, DB.with_name(DB.name + "-wal"), drift_file()):
        try:
            info = path.stat()
            stamp.append((info.st_mtime_ns, info.st_size))
        except OSError:
            stamp.append(None)
    if CACHE.get(label, (None,))[0] != stamp:
        CACHE[label] = (stamp, build())
    return CACHE[label][1]


def library_cards():
    have = [r["name"] for r in query("PRAGMA table_info(model_memory)")]
    wanted = [c for c in have if c not in ("model_sample", "model_blob")]
    sizes = [f"COALESCE(length({c}), 0)" for c in ("model_sample", "model_blob") if c in have]
    rows = query(f"SELECT {', '.join(wanted)}, {' + '.join(sizes) or '0'} AS bytes FROM model_memory ORDER BY rowid DESC")
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    cards = [card(r) for r in rows]
    # duplicates: same model key and identical data; rows are newest first
    groups = {}
    for r, c in zip(rows, cards):
        if r.get("data_fingerprint"):
            groups.setdefault((r.get("model_type"), r["data_fingerprint"]), []).append(c)
    for group in groups.values():
        for i, c in enumerate(group):
            c["copies"], c["older_copy"] = len(group) - 1, i > 0
    return cards


def checks():
    memory_checks = MemoryHealthHandler()
    return memory_checks, memory_checks.load_matcher(str(DB))
 
 
def all_rows():
    rows = query("SELECT * FROM model_memory ORDER BY rowid DESC")
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return rows
 
 
def clean(v):
    """Browsers reject NaN and Infinity in JSON."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v
 
 
 
def delete(req):
    """The only code that writes. Backs up the whole database before removing anything."""
    if not ALLOW_DELETE:
        raise PermissionError("Deleting is off. Restart with --allow-delete.")
    names = sorted(set(req.get("names") or []))
    if req.get("confirm") != "DELETE" or not names:
        raise ValueError("Select at least one model and type DELETE.")
    backup = DB.with_name(f"{DB.name}.backup-{datetime.now():%Y%m%d-%H%M%S-%f}")
    source, target = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True), sqlite3.connect(backup)
    try:
        source.backup(target)
    finally:
        source.close()
        target.close()
    conn = sqlite3.connect(DB.as_uri() + "?mode=rw", uri=True, timeout=5)
    note = ""
    try:
        with conn:      # one transaction: all or nothing
            count = sum(conn.execute("DELETE FROM model_memory WHERE memory_name = ?", (n,)).rowcount for n in names)
        try:
            conn.execute("VACUUM")
        except sqlite3.OperationalError:
            note = "The file could not be shrunk because it is in use."
    finally:
        conn.close()
    return {"deleted": count, "backup": str(backup), "note": note}
 
 
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # refuse other host names, so a website cannot reach this server through DNS rebinding
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.send(403, "Forbidden", "text/plain")
        url = urlparse(self.path)
        
        try:
            if url.path == "/":
                return self.send(200, PAGE, "text/html")
            if url.path == "/api/memories":
                data = cached("cards", library_cards)
            elif url.path == "/api/history":
                data = load_history()
            elif url.path == "/api/map":
                data = cached("map", similarity_map)
            elif url.path == "/api/mode":
                data = {"allow_delete": ALLOW_DELETE}
            elif url.path == "/api/health":
                mod, matcher = checks()
                rows, log = all_rows(), drift_log()
                data = mod.health(matcher, rows, installed_sklearn())
                alerts = {r["memory_name"]: drift_alert(r, log) for r in rows}
                for item in data:
                    if alerts.get(item["name"]):
                        item["issues"].insert(0, alerts[item["name"]])
                data.sort(key=lambda i: -len(i["issues"]))
            elif url.path == "/api/memory":
                data = detail(parse_qs(url.query).get("name", [""])[0])
            else:
                return self.send(404, "Not found", "text/plain")
            self.send(200, json.dumps(clean(data)), "application/json")
        except Exception as e:
            self.send(500, json.dumps({"error": f"Could not read this: {e}"}), "application/json")
 
    def do_POST(self):
        # a JSON content type cannot be sent by another website without a preflight, which is never answered
        if (self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost")
                or self.headers.get("Content-Type") != "application/json" or self.path not in ("/api/check", "/api/score", "/api/delete", "/api/drift", "/api/predict", "/api/batch")):
            return self.send(403, "Forbidden", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 50_000_000:
                raise ValueError("the file is larger than 50 MB")
            req = json.loads(self.rfile.read(length))
            if self.path == "/api/delete":
                data = delete(req)
            elif self.path == "/api/drift":
                rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (req["name"],))
                df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
                data = check_drift(rows[0], df, req.get("file") or "upload")
            elif self.path == "/api/batch":
                rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (req["name"],))
                df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
                data = predict_batch(rows[0], df, req.get("names"))
            elif self.path == "/api/predict":
                rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (req["name"],))
                data = predict_one(rows[0], req["values"])
            elif self.path == "/api/score":
                rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (req["name"],))
                data = score(rows[0], req)
                try:
                    data["history"] = record_score(rows[0], data, req.get("file") or "upload", req["csv"])
                except Exception as e:
                    data["history_error"] = f"This result could not be saved: {e}"
            else:
                mod, matcher = checks()
                rows, version = all_rows(), installed_sklearn()
                data = mod.diagnose(matcher, rows, req, version)
                data["candidates"] = mod.rank(matcher, rows, req, version)
                closest = data.get("name") or next((c["name"] for c in data["candidates"]
                                                    if c["similarity"] is not None), None)
                row = next((r for r in rows if r["memory_name"] == closest), None)
                if row:
                    try:
                        df = pd.read_csv(io.StringIO(req["csv"]), float_precision="round_trip")
                        df = df.drop(columns=[req.get("target")], errors="ignore")
                        data["columns"] = check_drift(row, df, "", record=False)["columns"]
                        data["compared"] = closest
                    except Exception as e:
                        data["columns_note"] = str(e)
                
            self.send(200, json.dumps(clean(data)), "application/json")
        except Exception as e:
            self.send(500, json.dumps({"error": f"Could not check this: {e}"}), "application/json")
 
    def send(self, code, text, kind):
        body = text.encode("utf-8", "replace")
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="View PipelineAssembly memories in a browser.")
    ap.add_argument("database")
    ap.add_argument("--allow-delete", action="store_true", help="enable the Cleanup page")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--drift", nargs=2, metavar=("MEMORY_NAME", "CSV"),
                    help="check new data for drift, then exit: 0 none, 1 drift, 2 could not check")
    args = ap.parse_args()
    DB = Path(args.database).resolve()
    ALLOW_DELETE = args.allow_delete
    if not DB.is_file():
        raise SystemExit(f"No such file: {DB}")
    check_layout()
    if args.drift:
        name, path = args.drift
        rows = query("SELECT * FROM model_memory WHERE memory_name = ?", (name,))
        if not rows:
            sys.exit(f"No memory named {name!r}")
        try:
            result = check_drift(rows[0], pd.read_csv(path, float_precision="round_trip"), Path(path).name)
        except Exception as e:
            print(f"Could not check drift: {e}", file=sys.stderr)
            sys.exit(2)
        for column, status, note, missing in result["columns"]:
            print(f"{status:12} {column}: {note} (missing {missing})")
        sys.exit(1 if result["drifted"] else 0)
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
