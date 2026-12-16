"use strict";
const $ = id => document.getElementById(id);
const icons = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  bars: '<path d="M3 3v18h18M8 16v-5m5 5V5m5 11V8"/>',
  book: '<path d="M12 6C9 4 6 4 2 4.5v15C6 19 9 19 12 21c3-2 6-2 10-1.5v-15C18 4 15 4 12 6v15"/>',
  sliders: '<path d="M3 6h4m4 0h10M3 12h11m4 0h3M3 18h4m4 0h10"/><circle cx="9" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="9" cy="18" r="2"/>',
  spark: '<path d="M10 3q1.2 8 9 9.5Q11.2 14 10 22q-1.2-8-9-9.5Q8.8 11 10 3zM19 1v6m-3-3h6m-2 13v4m-2-2h4"/>',
  trend: '<path d="m2 17 7-7 4 4 8-9m-7 0h7v7"/>',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5m0-9v.3"/>',
  arrow: '<path d="M3 12h17m-6-6 6 6-6 6"/>',
  close: '<path d="m5 5 14 14M5 19 19 5"/>',
  reset: '<path d="M3 4v6h6M3 10a9 9 0 1 1 2 8"/>'
};
document.querySelectorAll("i[data-icon]").forEach(el => {
  el.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[el.dataset.icon]}</svg>`;
});

const avg = scores => scores.reduce((sum, v) => sum + v, 0) / scores.length;
const category = score => score >= 80 ? "High" : score >= 60 ? "Average" : "Low";
const fmt = score => score.toFixed(2);
const actual = data.actual;
const current = avg(actual);
const [min, max] = data.bounds;
const drop = actual[0] - actual[1];
const warning = drop > data.largestDrop
  ? `Your ${drop}-point drop exceeds the largest drop in synthetic training data (${data.largestDrop} points). This forecast is especially uncertain.`
  : "These estimates use synthetic training data. Actual scores may differ.";
$("caution").textContent = warning;
$("range-note").textContent = warning;
$("observed").textContent = `${data.name} scored ${actual[0]} in Round 1 and ${actual[1]} in Round 2. The reported average of ${current} includes the zero. The updated file ${data.source} covers 18 students and contains no results for Rounds 3–5.`;
$("sim-intro").textContent = `Try future scores without changing your ML forecast. Round 1 stays at ${actual[0]} and Round 2 stays at ${actual[1]}.`;

// Inference uses the fitted parameters exported by train.py.
function infer(model, firstTwo) {
  const x = [avg(firstTwo), firstTwo[1] - firstTwo[0]]
    .map((v, i) => (v - data.center[i]) / data.scale[i]);
  if (Array.isArray(model)) {
    return model[0].map((b, j) => b + model[1][j]*x[0] + model[2][j]*x[1]);
  }
  let node = model;
  while (!Array.isArray(node)) node = x[node.col] <= node.cut ? node.left : node.right;
  return node;
}
const forecast = model => infer(model, actual).map(v => Math.max(min, Math.min(max, v)));
function classify(model) {
  const weights = infer(model, actual);
  return ["Low","Average","High"][weights.indexOf(Math.max(...weights))];
}
const future = forecast(data.reg[data.regIndex].model);
const scores = [...actual, ...future];
$("name").textContent = data.name;
$("next").textContent = fmt(future[0]);
$("delta").textContent = (future[0] >= current ? "+" : "") + fmt(future[0] - current);
if (future[0] < current) document.querySelector(".change i").style.transform = "scaleY(-1)";
$("final").textContent = fmt(avg(scores));
$("class").textContent = classify(data.cls[data.clsIndex].model);
$("current").textContent = fmt(current);
$("scores").innerHTML = scores.map((s, i) => `
  <div class="score ${i < 2 ? "actual" : ""}">
    <span>Round ${i+1}</span><strong>${fmt(s)} <small>pts</small></strong>
    <div class="status">${i < 2 ? "Actual" : "Predicted"}</div>
  </div>`).join("");

// A family of curves draws the decorative wave directly at screen resolution.
$("wave").innerHTML = `<defs><linearGradient id="silk"><stop stop-color="#bbb0ff" stop-opacity="0"/>
  <stop offset=".54" stop-color="#b6bbff" stop-opacity=".33"/><stop offset="1" stop-color="#e3dbff" stop-opacity=".75"/></linearGradient></defs>` +
  Array.from({length:56}, (_,i) => `<path d="M 70 ${192+i*2.3} C 260 ${265-i*1.2}, 270 ${182+i*1.4}, 333 ${121+i*1.5} S 409 ${39+i*2.7}, 475 ${47+i*3.2}" fill="none" stroke="url(#silk)" stroke-width=".88"/>`).join("");

function drawChart() {
  const box = $("chart"), w = box.clientWidth, h = box.clientHeight;
  if (!w) return;
  const small = w < 425;
  const left = small ? 36 : 47, end = w - (small ? 22 : 37), bottom = h - 36;
  const step = Math.max(1, Math.ceil((Math.max(...scores) - Math.min(...scores)) / 4));
  const base = Math.max(min, Math.floor(Math.min(...scores) / step)*step - step);
  const count = Math.ceil((Math.max(...scores)-base)/step);
  const x = i => left + i*(end-left)/4;
  const y = s => bottom - (s-base)*(bottom-31)/(step*count);
  const point = i => `${x(i)},${y(scores[i])}`;
  const d = [1,2,3,4].map(point).join(" ");
  const line = (i, s) => `<line x1="30" y1="${y(s)}" x2="${w-4}" y2="${y(s)}" stroke="#e2e4ee" stroke-dasharray="${i ? "4 4":"0"}"/>
                         <text x="15" y="${y(s)+4}" text-anchor="end">${s}</text>`;
  box.innerHTML = `<svg role="img" aria-label="Scores by round, actual then predicted: ${scores.map(fmt).join(", ")}" viewBox="0 0 ${w} ${h}">
    <defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#8b71fb" stop-opacity=".22"/><stop offset="1" stop-color="#aa99ff" stop-opacity=".025"/></linearGradient>
    <linearGradient id="green" x2="0" y2="1"><stop stop-color="#27bf9c" stop-opacity=".17"/><stop offset="1" stop-color="#27bf9c" stop-opacity=".02"/></linearGradient></defs>
    ${Array.from({length:count+1},(_,i)=>line(i, base+i*step)).join("")}
    <polygon points="${point(0)} ${point(1)} ${x(1)},${bottom} ${x(0)},${bottom}" fill="url(#green)"/>
    <polygon points="${d} ${end},${bottom} ${x(1)},${bottom}" fill="url(#fill)"/>
    <polyline points="${point(0)} ${point(1)}" stroke="#0c977f" stroke-width="3"/>
    <polyline points="${d}" stroke="#6745eb" stroke-width="3" stroke-dasharray="7 7" stroke-linecap="round" fill="none"/>
    ${scores.map((s,i)=>`<g text-anchor="middle">
      <text x="${x(i)}" y="${h-5}">${small ? "R" : "Round "}${i+1}</text>
      <circle cx="${x(i)}" cy="${y(s)}" r="5.5" stroke="${i<2?"#0c977f":"#6745eb"}" stroke-width="3" fill="white"/>
      <text class="value ${i<2?"real":""}" x="${x(i)+(s===base?6:0)}" y="${y(s)-(s===base?32:16)}">${fmt(s)}</text></g>`).join("")}
  </svg>`;
}
new ResizeObserver(drawChart).observe($("chart"));

function compare(key) {
  const reg = key === "reg", entries = data[key], selected = data[key+"Index"];
  const display = n => reg ? n.toFixed(3) : (100*n).toFixed(2)+"%";
  const fields = reg ? ["MAE","MSE","RMSE","R²","Round 3","Round 4","Round 5"] :
                       ["Accuracy","Precision","Recall","F1","Category"];
  const selection = reg ? "lowest validation RMSE" : "highest validation macro F1";
  $(key+"-note").textContent = entries[selected].name+" had the "+selection+" ("+
    display(entries[selected].val)+"). The dashboard uses its predictions.";
  const names = entries.map((m,i)=>m.name+(i===selected?'<span class="selected">Selected</span>':""));
  const rows = entries.map(m=>[...m.metrics.map(display),...(reg ? forecast(m.model).map(fmt) : [classify(m.model)])]);
  const makeTable = (layout,headers,keys,values)=>`<table class="${layout}"><thead><tr>
    ${headers.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>
    ${keys.map((k,i)=>`<tr><th scope="row">${k}</th>${values[i].map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}
    </tbody></table>`;
  $(key+"-table").innerHTML = makeTable("wide",["Model",...fields],names,rows)
    + makeTable("compact",["Metric",...names],fields,fields.map((_,i)=>rows.map(row=>row[i])));
  const metricIndex = reg ? 2 : 3;
  const cap = reg ? Math.ceil(Math.max(...entries.map(m=>m.metrics[2]))) : 1;
  $(key+"-bars").innerHTML = `<b>${reg?"Test RMSE in points":"Test macro F1"}</b>` +
    entries.map((m,i)=>`<div class="measure">${m.name}<div><span class="${i===selected?"active":""}"
    style="width:${m.metrics[metricIndex]*100/cap}%"></span></div>${display(m.metrics[metricIndex])}</div>`).join("");
}
compare("reg");
compare("cls");
const labels = ["Low","Average","High"];
$("matrices").innerHTML = data.cls.map(m => `<table><caption>${m.name}</caption>
  <thead><tr><th>Actual ↓</th>${labels.map(l=>`<th>${l}</th>`).join("")}</tr></thead>
  <tbody>${m.matrix.map((row,i)=>`<tr><th scope="row">${labels[i]}</th>${row.map((n,j)=>`<td class="${i===j?"hit":""}">${n}</td>`).join("")}</tr>`).join("")}</tbody></table>`).join("");

function showPage() {
  const route = ["models","method"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
  document.querySelectorAll("nav a").forEach(a=>{
    const active = a.dataset.route === route;
    $(a.dataset.route).hidden = !active;
    if (active) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",showPage);
showPage();

// The simulator owns its own inputs and cannot mutate the ML estimates.
$("controls").innerHTML = future.map((v,i)=>`<div class="control">
  <label for="n${i}">Round ${i+3}</label>
  <input id="r${i}" aria-label="Round ${i+3} slider" type="range" min="${min}" max="${max}" step=".01">
  <input type="number" id="n${i}" min="${min}" max="${max}" step=".01" required></div>`).join("");
function simulate() {
  const inputs = future.map((_,i)=>$("n"+i));
  const valid = inputs.every(el=>el.validity.valid);
  // Integer hundredths keep exact category boundaries stable for decimal inputs.
  const total = [...actual,...inputs.map(el=>el.valueAsNumber)].reduce((s,n)=>s+Math.round(n*100),0);
  const value = total / 500;
  $("sim-avg").textContent = valid ? (total % 5 ? value.toFixed(3) : fmt(value)) : "—";
  $("sim-class").textContent = valid ? category(value) : "—";
  const earned = actual[0] + actual[1];
  $("hint").textContent = valid
    ? `To reach the Average category, you need ${5*60-earned} points across the last three rounds. With a ${max}-point cap, the highest final average is ${(earned+3*max)/5}.`
    : `Enter a score from ${min} to ${max} with up to two decimal places for each round.`;
}
function reset() {
  future.forEach((v,i)=>{ $("n"+i).value = $("r"+i).value = fmt(v); });
  simulate();
}
future.forEach((_,i)=>{
  const slider = $("r"+i), input = $("n"+i);
  slider.oninput = ()=>{ input.value = fmt(slider.valueAsNumber); simulate(); };
  input.oninput = ()=>{ if (input.validity.valid) slider.value = input.value; simulate(); };
});
reset();
$("simulate").onclick = ()=>$("sim").showModal();
$("reset").onclick = reset;
$("done").onclick = document.querySelector(".close").onclick = ()=>$("sim").close();
