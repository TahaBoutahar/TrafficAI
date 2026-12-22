export default function({parentElement,data}) {
let disposed=false, stop
const {compressed,scenario,runKey,decisions,focus,showForecast}=data
const bytes=Uint8Array.from(atob(compressed),x=>x.charCodeAt(0))
const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
new Response(stream).json().then(run=>{if(!disposed)stop=mount(run)}).catch(error=>{
 const el=parentElement.querySelector("#source")
 if(el)el.textContent="City replay unavailable. Reload to try again."
 console.error(error)
})
return ()=>{disposed=true;stop?.()}
function mount(run){
const root=parentElement.querySelector("#traffic-home")
const $=id=>root.querySelector("#"+id)
const {frames,readings}=run
const reviewURL="./Reviews?run="+runKey
$("review").href=reviewURL
const pending=run.cases.filter((r,i)=>!decisions[i]||decisions[i]==="Pending").length
$("review").textContent="Ticket review ("+pending+")"
const kind=c=>c.type==="red_light"?"Red-light crossing":"Speeding"
const caseRoad=c=>c.junction-1
let site=4,time=0, paused=matchMedia("(prefers-reduced-motion: reduce)").matches, bin=-1
let unit=$("unit").value, factor=1.609344
const speed=v=>(v*factor).toFixed(1)+" "+unit
const clock=t=>[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,"0")).join(":")
$("source").textContent=scenario+" · SUMO replay"
const sites=run.signals.map(()=>"Incoming roads")
const place=i=>(i+1)+" · "+sites[i]
sites.forEach((_,i)=>$("location").add(new Option("Junction "+place(i),i)))
$("location").onchange=e=>{site=+e.target.value;update()}
const checks=run.risk
const flags=frames.map(([,cars])=>cars.filter(c=>c[3]<.1).length)
const peak=flags.indexOf(Math.max(...flags))
let highlight=-1
function go(t,road,id=-1){
 time=Math.min(1800,Math.max(0,t));paused=true;highlight=id
 if(road!=null)site=road
 map?.fit(); button();update();draw();$("road").scrollIntoView()
}
const reds=run.cases.filter(c=>c.type==="red_light")
const speeding=new Set(run.cases.filter(c=>c.type==="speeding").map(c=>c.id))
const both=new Set(reds.filter(c=>speeding.has(c.id)).map(c=>c.id))
const showCase=c=>go(c.time,caseRoad(c),c.id)
$("violationstrip").innerHTML='<strong>'+"Fine-tuned ML"+'</strong><span id="progressFlags"></span><span>Full replay · '+reds.length+' red-light flags</span><span>'+(run.cases.length-reds.length)+' speeding flags</span><span>'+both.size+' vehicles with both</span>'+(reds.length?'<button id="watchRed">Show red-light crossing →</button>':'')
let redIndex=0
if(reds.length)$("watchRed").onclick=()=>showCase(reds[redIndex++%reds.length])
const percent=n=>(n*100).toFixed(1)+"%"
const {violations}=run.evaluation
const comparison=data.contextScores[runKey]
data.contextReplay.forEach((batch,i)=>batch.forEach((info,j)=>Object.assign(readings[i+11][j],info)))
const table=(headers,rows)=>"<table><thead><tr>"+headers.map(h=>"<th>"+h+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row=>"<tr>"+row.map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody></table>"
$("mlperformance").innerHTML=table(["Violation","Model","Correct flags","False alarms","Missed","Precision","Recall","F1"],
 Object.entries(violations).flatMap(([type,v])=>[["Previous",v.baseline],["Fine-tuned",v.test]].map(([label,m])=>
 [kind({type}),label,m.hits,m.false_alerts,m.misses,percent(m.precision),percent(m.recall),"<b>"+percent(m.f1)+"</b>"])))
$("caseSource").textContent="Review queue · "+scenario+" · 30-minute replay"
function renderForecastTest(){
 const value=v=>(v*factor).toFixed(3)
 const {overall,horizons,runs,wins,baseline}=comparison
 const delta=r=>Math.abs(100*(r.drl-r.dl)/r.dl).toFixed(2)+"% "+(r.drl<r.dl?"lower":r.drl>r.dl?"higher":"change")
 const impact=r=>'<b class="'+(r.drl<=r.dl?"gain":"loss")+'">'+delta(r)+'</b>'
 $("verdict").textContent=scenario+" · Forecast error was "+delta(overall)+" with the upgraded analyst."
 $("benchmarkInfo").textContent=runs.flatMap(r=>r.pairs).reduce((n,v)=>n+v,0).toLocaleString("en-US")+" paired forecasts across six new SUMO runs. Mean absolute speed error in "+unit+". Lower is better. Runs and horizons have equal weight."
 $("forecastStats").innerHTML=[["DL alone",overall.dl],["Previous DL + DRL",overall.previous],["Upgraded DL + DRL",overall.drl]].map(([label,n])=>"<div><strong>"+value(n)+" "+unit+"</strong>"+label+"</div>").join("")
 const row=(label,r)=>[label,value(r.dl),value(r.previous),value(r.fixed),value(r.drl),impact(r)]
 const headings=["Ahead","DL alone","Previous DRL","Fixed strategy","Upgraded DRL","vs DL alone"]
 $("comparison").innerHTML=table(headings,[...[15,30,60].map((t,i)=>row(t+" min",Object.fromEntries(Object.entries(horizons).map(([k,v])=>[k,v[i]])))),row("Average",overall)])
 $("runBreakdown").innerHTML=table(["SUMO seed",...headings.slice(1)],runs.map(r=>row(r.seed,r.averages)))
 $("context").textContent="The upgraded analyst beat DL alone in "+wins+" of 6 runs. Forecast error was "+delta({dl:overall.fixed,drl:overall.drl})+" compared with the best fixed strategy selected on validation runs ("+baseline+")."
 $("citySummary").innerHTML=table(["City","DL alone","Previous DRL","Upgraded DRL","vs DL alone","vs previous DRL","Wins vs DL"],
 Object.entries(data.contextScores).map(([city,test])=>{
   const m=test.overall,name=data.summary[city].name
   return [city===runKey?"<b>"+name+"</b>":name,value(m.dl),value(m.previous),value(m.drl),impact(m),impact({dl:m.previous,drl:m.drl}),test.wins+" of 6"]
 }))
 $("cityUnits").textContent="Average speed error in "+unit+" across six unseen SUMO runs per city. Lower is better. All three methods use the same DL predictor."
 $("gainSummary").textContent="Forecast error with DRL · "+delta(overall)+" vs DL alone on six test runs"
 $("mlSummary").innerHTML=table(["City","Speeding F1","Red-light F1"],Object.values(data.summary).map(m=>[m.name,percent(m.speeding),percent(m.red_light)]))
 $("fixedSummary").textContent="Compared with always using the best fixed strategy ("+baseline+"), the upgraded analyst’s error in "+data.summary[runKey].name+" was "+delta({dl:overall.fixed,drl:overall.drl})+"."
 const split=$("extendedSplit").value
 const rows=[]
 for(const [city,tests] of Object.entries(data.extension)){
   const {scores,runs}=tests[split]
   for(const version of ["longer","expanded"]){
     const result=scores[version]
     if(!result)continue
     const name=data.summary[city].name+(version==="expanded"?" · More data":"")
     rows.push([name,value(scores.dl.mae),value(scores.tuned.mae),value(result.mae),
       impact({dl:scores.dl.mae,drl:result.mae}),impact({dl:scores.tuned.mae,drl:result.mae}),
       result.wins+" of "+runs.length])
   }
 }
 $("extendedTable").innerHTML=table(["City","DL only","Earlier DRL","Extended DRL","vs DL only","vs earlier DRL","Wins vs DL"],rows)
 const sample=data.extension[runKey][split]
 const variants={dl:"DL only",tuned:"Earlier DRL",longer:"Extended DRL",expanded:"Extended with more data",always:"Always smooth"}
 $("extendedHorizon").innerHTML=table(["Model · "+data.summary[runKey].name,"15 min","30 min","60 min","Wins vs earlier DRL"],
   Object.entries(sample.scores).map(([k,v])=>[variants[k],...v.horizons.map(value),k==="tuned"?"—":v.beat_current+" of "+sample.runs.length]))
 $("extendedNote").textContent="Mean absolute speed error in "+unit+". Lower is better. Each run and forecast horizon has equal weight. The analyst chooses between the measured speed and a smoothed reading. In "+data.summary[runKey].name+", the extended analyst shifted individual forecasts by "+value(sample.scores.longer.shift)+" "+unit+" on average compared with DL alone."
}
$("extendedSplit").onchange=renderForecastTest
renderForecastTest()

const jumps=[...reds.map(c=>({t:c.time,label:"Red light · J"+c.junction+" · Vehicle "+c.id,id:c.id,road:caseRoad(c)})),{t:peak*2,label:"Longest queue"}]
jumps.sort((a,b)=>a.t-b.t)
$("jump").add(new Option("Jump to incident…",""))
jumps.forEach((j,i)=>$("jump").add(new Option(clock(j.t)+"  "+j.label,i)))
$("jump").onchange=e=>{if(e.target.value!==""){const j=jumps[+e.target.value];go(j.t,j.road,j.id);e.target.value=""}}
function update(){
 const idx=11+Math.floor(time/300)
 bin=idx
 const row=readings[idx][site]
 $("location").value=site
 $("summary").textContent=sites.length+" monitored junctions · Junction "+(site+1)+" averages "+speed(row.observed)+"."
 $("current").textContent=speed(row.observed)
 $("delta").textContent=(row.change<0?"↓ ":"↑ ")+speed(Math.abs(row.change))+" in 5 min"
 $("future").innerHTML=row.forecast.map((v,i)=>`<div>In ${[15,30,60][i]} min<strong>${speed(v)}</strong><small>DL alone ${speed(row.baseline[i])}</small><small>${row.strategies[i]}</small></div>`).join("")
 const phase=row.phase<0?"Signal unavailable":"Phase "+row.phase+" · "+Math.round(row.green*100)+"% of movements green"
 $("insight").textContent="DRL inputs at "+clock(idx*300-3300)+" · "+row.density.toFixed(1)+" vehicles per lane-km · "+row.queue.toFixed(1)+" m average longest queue · "+phase+" · Nearby speed "+speed(row.near)+" · Last 15-minute DL forecast was "+speed(Math.abs(row.lastError))+(row.lastError>=0?" below":" above")+" the measurement."
 const past=readings.slice(idx-11,idx+1).map(b=>b[site].observed)
 const predicted=[past[11],...row.forecast], max=Math.ceil(Math.max(...past,...predicted)*factor/10)*10
 const x=m=>30+(m+55)*342/115, y=v=>103-v*factor*89/max
 const line=(data,minutes,color,dash="")=>'<polyline fill="none" stroke="'+color+'" stroke-width="3" stroke-linejoin="round" stroke-dasharray="'+dash+'" points="'+data.map((v,i)=>x(minutes[i])+','+y(v)).join(' ')+'"/>'
 const label=(px,py,text)=>'<text x="'+px+'" y="'+py+'" text-anchor="middle" font-size="11" fill="#526879">'+text+'</text>'
 $("graph").innerHTML='<svg viewBox="0 0 400 134" role="img" aria-label="Speed over the past hour and estimates for the next hour">'+[0,max/2,max].map(n=>'<path d="M30 '+y(n/factor)+'h342" stroke="#e1e8ee"/>'+label(12,y(n/factor)+4,n)).join("")+
 '<path d="M'+x(0)+' 8v98" stroke="#aab7c7" stroke-dasharray="3 3"/>'+line(past,past.map((_,i)=>i*5-55),"#087b66")+line(predicted,[0,15,30,60],"#5868ce","6 4")+
 predicted.map((v,i)=>'<circle cx="'+x([0,15,30,60][i])+'" cy="'+y(v)+'" r="4" fill="'+(i?"#5868ce":"#087b66")+'"/>').join("")+
 label(x(-45),124,"45 min ago")+label(x(0),124,"Now")+label(x(30),124,"+30 min")+label(x(60),124,"+1 hr")+"</svg>"
}
$("unit").onchange=e=>{unit=e.target.value;factor=unit==="mph"?1:1.609344;update();renderForecastTest()}
for(const [key,area] of [["overview","road"],["violations","violation-title"],["results","checks"],["accuracy","quality"]]){
 $(key).onclick=()=>{for(const k of ["overview","violations","results","accuracy"])$(k).classList.toggle("active",k===key);$(area).scrollIntoView({behavior:"smooth"})}
}
$("gainSummary").onclick=()=>$("accuracy").click()
function button(){
 $("play").textContent=paused?"▶":"Ⅱ"
 $("play").setAttribute("aria-label",paused?"Play":"Pause")
}
$("play").onclick=()=>{if(time>=1800)time=0;paused=!paused;button()}
$("position").oninput=e=>{time=+e.target.value;update()}
const canvas=$("junction"),ctx=canvas.getContext("2d")
let w,h,scale,background
function rect(x,y,a,b,c,r=0){
 ctx.fillStyle=c;ctx.beginPath();ctx.roundRect(x,y,a,b,r);ctx.fill()
}
$("settings").textContent="30-minute replay · "+scenario
$("stats").innerHTML=[["Peak stopped",flags[peak]],["Monitored junctions",sites.length],["Violation flags",run.cases.length]].map(([k,v])=>"<div><strong>"+v+"</strong>"+k+"</div>").join("")
$("conclusion").textContent="At "+clock(peak*2)+", "+flags[peak]+" vehicles were stopped across the city. The average was "+(flags.reduce((a,b)=>a+b,0)/flags.length).toFixed(1)+". Vehicles waiting at lights count too."
function results(){
 const points=readings.slice(11)
 let errors=[],raw=[]
 for(let i=0;i<points.length-3;i++)points[i].forEach((row,j)=>{
 const actual=points[i+3][j].observed
 errors.push(Math.abs(row.forecast[0]-actual));raw.push(Math.abs(row.baseline[0]-actual))
 })
 const mean=arr=>speed(arr.reduce((a,b)=>a+b,0)/arr.length)
 const cards=[
 ["Blocked lanes now","Red rings mark model warnings. These runs have no verified blockage labels."],
 ["30 seconds ahead","The model checks incoming roads every 30 seconds. A warning on any approach flags the junction."],
 ["Traffic analyst",points.flat().flatMap(r=>r.strategies).filter(k=>k!=="Direct").length+" of "+points.flat().length*3+" forecasts used a filter or adjustment in this replay."],
 ["15-minute forecast",mean(errors)+" average error with the analyst, "+mean(raw)+" without it. This replay is too short to check the full 30- and 60-minute outlooks across multiple times."]]
 $("tests").innerHTML=cards.map(([title,text])=>"<div><b>"+title+"</b>"+text+"</div>").join("")
 $("rule").textContent="Speed checks require two readings more than 5 km/h above the lane limit, two seconds apart. Red-light checks use identifiable signal crossings. Flags need human review."
 const filter=$("caseFilter").value
 const visible=run.cases.map((r,i)=>({r,i})).filter(({r})=>filter==="all"||filter===r.type||(filter==="multiple"&&both.has(r.id)))
 const pages=Math.max(1,Math.ceil(visible.length/25))
 page=Math.min(page,pages-1)
 $("page").textContent=(page+1)+" / "+pages+" · "+visible.length+" cases"
 $("prev").disabled=page===0
 $("nextPage").disabled=page===pages-1
 $("cases").innerHTML='<table><thead><tr><th>Time</th><th>Vehicle</th><th>Reason</th><th>Near</th><th>Speed</th><th>ML score</th><th>Status</th><th>Evidence</th></tr></thead><tbody>'+visible.slice(page*25,page*25+25).map(({r,i})=>'<tr><td>'+clock(r.time)+'</td><td>'+r.id+'</td><td>'+kind(r)+'</td><td>J'+r.junction+'</td><td>'+speed(r.kmh/1.609344)+'</td><td>'+(r.score==null?'—':r.score.toFixed(3))+'</td><td>'+ (decisions[i]||"Pending")+'</td><td><button data-index="'+i+'">Show vehicle</button> <a target="_self" href="'+reviewURL+'&case='+i+'">Review</a></td></tr>').join("")+'</tbody></table>'
 if(!visible.length)$("cases").textContent="No matching flags for this run."
 $("cases").onclick=e=>{const c=run.cases[e.target.dataset.index];if(c)go(c.time,caseRoad(c),c.id)}
}
$("unit").addEventListener("change",results)
let page=0
$("caseFilter").onchange=()=>{page=0;results()}
$("prev").onclick=()=>{page--;results()}
$("nextPage").onclick=()=>{page++;results()}
function cityMap(){
 const roads=new Path2D()
 let left=Infinity,right=-Infinity,bottom=Infinity,top=-Infinity
 for(const lane of run.roads){
   lane.forEach(([x,y],i)=>{
     if(i)roads.lineTo(x,y);else roads.moveTo(x,y)
     left=Math.min(left,x);right=Math.max(right,x);bottom=Math.min(bottom,y);top=Math.max(top,y)
   })
 }
 let zoom=1,dx=0,dy=0,drag
 const X=x=>dx+(x-(right+left)/2)*scale,Y=y=>dy-(y-(top+bottom)/2)*scale
 function fit(){zoom=1;dx=dy=0;background=null}
 function resize(){
   scale=zoom*Math.min((w-32)/(right-left),(h-104)/(top-bottom))
   rect(-w/2,-h/2,w,h,"#122737")
   ctx.save()
   ctx.translate(X(0),Y(0));ctx.scale(scale,-scale)
   ctx.strokeStyle="#617c8b";ctx.lineWidth=Math.max(1.3/scale,3);ctx.lineJoin="round";ctx.stroke(roads)
   ctx.restore()
   background=document.createElement("canvas");background.width=canvas.width;background.height=canvas.height
   background.getContext("2d").drawImage(canvas,0,0)
 }
 function magnify(f,x=0,y=0){
   const z=Math.max(1,Math.min(16,zoom*f))
   dx=x+(dx-x)*z/zoom;dy=y+(dy-y)*z/zoom;zoom=z
   if(zoom===1)fit()
   background=null;draw()
 }
 canvas.style.touchAction="none";canvas.style.cursor="grab"
 canvas.setAttribute("aria-label",scenario+" traffic. Choose a junction in the forecast panel or click its ring.")
 canvas.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.002),e.offsetX-w/2,e.offsetY-h/2)}
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.offsetX,e.offsetY,dx,dy]}
 canvas.onpointermove=e=>{
   if(!drag)return
   dx=drag[2]+e.offsetX-drag[0];dy=drag[3]+e.offsetY-drag[1];background=null;draw()
 }
 canvas.onpointercancel=()=>{drag=null}
 canvas.onpointerup=e=>{
   if(!drag)return
   if(Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<5){
     let nearest=20
     run.signals.forEach(([x,y],i)=>{
       const d=Math.hypot(X(x)+w/2-e.offsetX,Y(y)+h/2-e.offsetY)
       if(d<nearest){site=i;nearest=d}
     })
     update();draw()
   }
   drag=null
 }
 root.querySelector(".compass").innerHTML='<button id="less" aria-label="Zoom out">−</button><button id="more" aria-label="Zoom in">+</button><button id="fit">Fit map</button>'
 $("more").onclick=()=>magnify(1.6);$("less").onclick=()=>magnify(1/1.6);$("fit").onclick=()=>{fit();draw()}
 $("location").addEventListener("change",fit)
 root.querySelector(".legend").innerHTML='<i></i>Moving<i></i>Stopped'+(frames.some(f=>f[1].some(c=>c[4]))?'<i style="background:#f6db5c"></i>Bus':'')+'<i style="background:none;border:1px solid white"></i>Junction'
 root.querySelector(".help").textContent="Click a ring to see its forecast. Drag to pan or scroll to zoom. Red rings indicate possible blockages. Warnings refresh every 30 simulated seconds and speeds every 5 minutes. Traffic follows repeated SUMO demand schedules."
 function paint(cars,fraction,risks){
   $("signal").textContent=scenario.split(",")[0]+" · J"+(site+1)
   const circle=(x,y,r)=>{ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2)}
   for(const [id,x,y,s,bus] of cars){
     const dest=next.get(id),a=X(x+((dest?.[1]??x)-x)*fraction),b=Y(y+((dest?.[2]??y)-y)*fraction)
     if(Math.abs(a)>w/2+10||Math.abs(b)>h/2+10)continue
     ctx.fillStyle=bus?"#f6db5c":s<.1?"#ff994d":"#60e2ce"
     circle(a,b,(bus?3.8:2)*Math.min(2,Math.sqrt(zoom)));ctx.fill()
     if(id===highlight){ctx.strokeStyle="white";ctx.lineWidth=2;circle(a,b,10);ctx.stroke()}
   }
   run.signals.forEach(([x,y],i)=>{
     const alert=risks[i][0]
     ctx.strokeStyle=alert?"#ff6575":"#d2e5f6";ctx.lineWidth=alert?2:1
     circle(X(x),Y(y),alert?9:6);ctx.stroke()
   })
   const [x,y]=run.signals[site],a=X(x),b=Y(y)
   ctx.strokeStyle="#8fffe1";ctx.lineWidth=2;circle(a,b,13);ctx.stroke()
   rect(a+9,b-27,33,19,"#adffe5",6)
   ctx.font="bold 12px sans-serif";ctx.textAlign="center";ctx.fillStyle="#103637";ctx.fillText("J"+(site+1),a+25,b-13)
 }
 return {fit,resize,paint}
}
const map=cityMap()
function base(){
 const ratio=Math.min(devicePixelRatio,2)
 w=canvas.clientWidth;h=canvas.clientHeight
 if(!w||!h)return
 canvas.width=w*ratio;canvas.height=h*ratio
 scale=Math.min(w/800,h/780)
 ctx.setTransform(ratio,0,0,ratio,w*ratio/2,h*ratio/2)
 map.resize()
}
let lastFrame=-1,next
let lastFlagCount=-1
function draw(){
 const count=run.cases.findIndex(c=>c.time>time)
 const shown=count<0?run.cases.length:count
 if(lastFlagCount!==shown){
   lastFlagCount=shown
   $("progressFlags").textContent=shown+" flags so far"
 }
 if(!background||!w||w!==canvas.clientWidth||h!==canvas.clientHeight)base()
 if(!w||!h)return
 ctx.drawImage(background,-w/2,-h/2,w,h)
 const index=Math.floor(time/2),cars=frames[index][1],fraction=time/2-index
 if(index!==lastFrame){next=new Map((frames[index+1]?.[1]||[]).map(v=>[v[0],v]));lastFrame=index}
 const risks=checks[Math.floor(time/30)]
 map.paint(cars,fraction,risks)
 $("traffic").textContent=cars.length
 $("waiting").textContent=flags[index]
 $("flow").textContent=risks.filter(v=>v[0]).length
 const incident=run.cases.find(c=>c.id===highlight&&c.time===Math.floor(time)&&c.type==="red_light")||run.cases.find(c=>c.id===highlight&&c.time===Math.floor(time))
 $("incident").textContent=incident?"Vehicle "+highlight+" · "+kind(incident)+" · "+speed(incident.kmh/1.609344)+(incident.score==null?"":" · Model score "+incident.score.toFixed(3)):"Select a junction to inspect traffic"
 const risk=risks[site]
 $("warning").textContent="Model now · "+(risk[0]?"Possible blockage":"No warning")+"   /   In 30 sec · "+(risk[1]?"Possible blockage":"No warning")
 $("warning").className=risk.some(Boolean)?"alert":""
 $("elapsed").textContent=clock(time)
 $("position").value=Math.floor(time)
 if(bin!==11+Math.floor(time/300))update()
}
let last=performance.now(),raf
function tick(now){
 if(!root.isConnected)return
 if(!document.hidden&&(!paused||!w||w!==canvas.clientWidth||h!==canvas.clientHeight)){
   if(!paused)time=Math.min(1800,time+Math.max(0,Math.min(120,now-last))*parseFloat($("rate").value)/1000)
   if(time>=1800){paused=true;button()}
   draw()
 }
 last=now;raf=requestAnimationFrame(tick)
}
$("location").addEventListener("change",draw)
$("position").addEventListener("input",draw)
button();update();results();draw()
const chosen=run.cases[focus]
if(chosen)go(chosen.time,caseRoad(chosen),chosen.id)
else if(data.showViolations) $("violations").click()
else if(data.showExtended){$("extended").open=true;$("extended").scrollIntoView()}
else if(data.showUpgrade) $("cityTests").scrollIntoView()
else if(showForecast) $("accuracy").click()
raf=requestAnimationFrame(tick)
return ()=>cancelAnimationFrame(raf)
}
}
