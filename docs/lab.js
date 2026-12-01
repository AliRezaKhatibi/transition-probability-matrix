/* XVARNA interactive dashboard. All computations run locally. */
"use strict";
const M=window.MarkovMath, el=id=>document.getElementById(id), num=id=>Number(el(id).value);
const presets={ergodic:[.2,.3,1],periodic:[1,1,1],absorbingA:[0,.3,0],absorbingB:[.4,0,1],identity:[0,0,.7],slow:[.01,.02,1],oscillatory:[.9,.8,1],stationary:[.2,.3,.6]};
let timer=null, model=null, animation=0, motionStart=0;
const f=x=>x.toFixed(4), clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function read(){return {a:num("a"),b:num("b"),x:num("x"),n:num("n"),walkers:num("walkers"),seed:clamp(Math.trunc(num("seed")||0),0,4294967295),mc:el("mc").checked}}
function rebuild(){const p=read();el("seed").value=p.seed;model={...p,exact:M.history(p.a,p.b,p.x,p.n),sim:p.mc?M.simulate(p.a,p.b,p.x,p.n,p.walkers,p.seed):null,diag:M.diagnostics(p.a,p.b,p.x)};el("t").max=p.n;el("t").value=clamp(num("t"),0,p.n);draw()}
function matrixHTML(p){return '<table class="matrix"><thead><tr><th>From / To</th><th>A</th><th>B</th></tr></thead><tbody>'+p.map((row,i)=>'<tr><th>'+["A","B"][i]+'</th>'+row.map(v=>'<td style="background:color-mix(in srgb,var(--jade) '+Math.round(v*48)+'%,var(--panel2))">'+f(v)+'</td>').join("")+'</tr>').join("")+'</tbody></table>'}
function network(a,b,x){
 const width=p=>1+7*p, opacity=p=>p===0?.18:1;
 return '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L6 3L0 6Z" fill="var(--gold)"/></marker></defs>'+
 '<g marker-end="url(#arrow)">'+
 [[ "ab","M245 100 Q380 12 515 100",a],["ba","M515 160 Q380 248 245 160",b],["aa","M135 85 C50 2 44 175 135 175",1-a],["bb","M625 85 C710 2 716 175 625 175",1-b]].map(([id,path,p])=>'<path id="edge-'+id+'" class="edge" d="'+path+'" stroke-width="'+width(p)+'" opacity="'+opacity(p)+'"/>').join("")+'</g>'+
 '<circle class="node" cx="190" cy="130" r="63"/><circle class="node" cx="570" cy="130" r="63"/>'+
 '<circle cx="190" cy="130" r="55" fill="none" stroke="var(--jade)" stroke-width="5" stroke-dasharray="'+(2*Math.PI*55*x)+' '+(2*Math.PI*55)+'" transform="rotate(-90 190 130)"/>'+
 '<circle cx="570" cy="130" r="55" fill="none" stroke="var(--gold)" stroke-width="5" stroke-dasharray="'+(2*Math.PI*55*(1-x))+' '+(2*Math.PI*55)+'" transform="rotate(-90 570 130)"/>'+
 '<text class="node-label" x="190" y="126" font-size="27">A</text><text class="node-label" x="570" y="126" font-size="27">B</text><text class="node-value" x="190" y="151">'+f(x)+'</text><text class="node-value" x="570" y="151">'+f(1-x)+'</text>'+
 '<text class="edge-label" x="380" y="43">A → B · '+a.toFixed(2)+'</text><text class="edge-label" x="380" y="232">B → A · '+b.toFixed(2)+'</text><text class="edge-label" x="65" y="207">'+(1-a).toFixed(2)+'</text><text class="edge-label" x="695" y="207">'+(1-b).toFixed(2)+'</text>'+
 [["ab",x*a],["ba",(1-x)*b],["aa",x*(1-a)],["bb",(1-x)*(1-b)]].filter(([,p])=>p>0).map(([id,p])=>'<circle id="dot-'+id+'" class="flow-dot" r="'+(3+5*Math.sqrt(p))+'" opacity="0"/>').join("");
}
function animate(now){if(!motionStart)motionStart=now;const active=el("motion").checked&&!window.matchMedia("(prefers-reduced-motion: reduce)").matches;
 for(const [i,id] of ["ab","ba","aa","bb"].entries()){const dot=el("dot-"+id),path=el("edge-"+id);if(!dot||!path)continue;dot.setAttribute("opacity",active?"1":"0");if(active){const u=((now-motionStart)*num("speed")/2200+i*.21)%1,pt=path.getPointAtLength(u*path.getTotalLength());dot.setAttribute("cx",pt.x);dot.setAttribute("cy",pt.y)}}
 animation=requestAnimationFrame(animate);
}
function chart(values,t,n,residual=false){
 const left=65,right=735,top=18,bottom=residual?193:238,X=i=>left+(right-left)*i/n,Y=v=>bottom-(bottom-top)*(residual?(Math.log10(Math.max(1e-16,v))+16)/(16+Math.log10(2)):v);
 const levels=residual?[1e-16,1e-12,1e-8,1e-4,1,2]:[0,.25,.5,.75,1];
 let s=levels.map(v=>'<path class="gridline" d="M'+left+' '+Y(v)+'H'+right+'"/><text class="charttext" x="'+(left-8)+'" y="'+(Y(v)+4)+'" text-anchor="end">'+(residual?v.toExponential(0):v)+'</text>').join("");
 s+='<path class="axis" d="M'+left+' '+top+'V'+bottom+'H'+right+'" fill="none"/>';
 for(const i of [...new Set([0,Math.round(n/4),Math.round(n/2),Math.round(3*n/4),n])])s+='<text class="charttext" x="'+X(i)+'" y="'+(bottom+18)+'" text-anchor="middle">'+i+'</text>';
 s+='<text class="charttext" x="400" y="'+(bottom+34)+'" text-anchor="middle">Transition step</text>';
 for(const [arr,color,dash] of values){s+='<polyline fill="none" stroke="var(--'+color+')" stroke-width="'+(dash?1.8:3)+'" '+(dash?'stroke-dasharray="5 4" opacity=".8"':'')+' points="'+arr.map((v,i)=>X(i)+','+Y(v)).join(" ")+'"/><circle cx="'+X(t)+'" cy="'+Y(arr[t])+'" r="'+(dash?3:4)+'" fill="var(--'+color+')"/>'}
 s+='<path d="M'+X(t)+' '+top+'V'+bottom+'" stroke="var(--muted)" stroke-dasharray="4 4"/>';return s;
}
function draw(){if(!model)return;const {a,b,x,n,walkers,exact,sim,diag}=model,t=num("t"),v=exact[t],res=Math.abs(M.next(a,b,v)-v)*2;
 const set=(id,value)=>{el(id).textContent=value};
 for(const [id,value] of Object.entries({av:a.toFixed(2),bv:b.toFixed(2),xv:x.toFixed(2),yb:(1-x).toFixed(2),nv:n,tv:t,sv:num("speed").toFixed(2)+"×",wv:walkers,kind:diag.label,ma:f(v),mb:f(1-v),res:res.toExponential(2),eig:diag.lambda.toFixed(4),stepLabel:"Step "+t+" / "+n,powerTitle:"Multi-step transition P^"+t,explanation:diag.explanation}))set(id,value);
 el("network").innerHTML=network(a,b,v);el("matrix").innerHTML=matrixHTML(M.matrix(a,b));el("power").innerHTML=matrixHTML(M.power(a,b,t));
 const curves=[[exact,"jade",false],[exact.map(z=>1-z),"gold",false]];if(sim)curves.push([sim,"jade",true],[sim.map(z=>1-z),"gold",true]);el("mcLegend").hidden=!sim;el("plot").innerHTML=chart(curves,t,n);
 el("residualPlot").innerHTML=chart([[exact.map(z=>Math.abs(M.next(a,b,z)-z)*2),"jade",false]],t,n,true);
 const bars=[["Exact A",v,"jade"],["Exact B",1-v,"gold"]];if(sim)bars.push(["Simulated A",sim[t],"jade"],["Simulated B",1-sim[t],"gold"]);
 el("bars").innerHTML=bars.map(([label,q,color])=>'<div><div class="barhead"><span>'+label+'</span><strong>'+f(q)+'</strong></div><div class="track"><div class="fill" style="width:'+100*q+'%;background:var(--'+color+')"></div></div></div>').join("");
 set("simerr",sim?"Monte Carlo absolute error (A): "+f(Math.abs(v-sim[t]))+" · "+walkers+" independent walkers":"Monte Carlo comparison disabled.");
 const facts=[["Unique stationary law",diag.unique?"Yes":"No"],["Stationary (A, B)",diag.unique?f(diag.pi)+", "+f(1-diag.pi):"Any distribution"],["Irreducible",diag.irreducible?"Yes":"No"],["Period-two behavior",diag.periodic?"Yes":"No"],["Absorbing states",diag.absorbing.join(", ")||"None"],["Converges from all starts",diag.convergesFromAll?"Yes":"No"],["Converges from this start",diag.convergesFromInitial?"Yes":"No"],["Mass conservation",(v+(1-v)).toFixed(4)]];
 el("facts").innerHTML=facts.map(([k,z])=>"<div><strong>"+k+"</strong>"+z+"</div>").join("");
 set("formula","x(t+1) = x(t)P;  x("+t+") = ["+f(x)+", "+f(1-x)+"] · P^"+t+" = ["+f(v)+", "+f(1-v)+"]");
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;el("play").textContent="Play";el("play").setAttribute("aria-pressed","false")}
function play(){if(timer!==null){stop();return}if(num("t")>=num("n"))el("t").value=0;el("play").textContent="Pause";el("play").setAttribute("aria-pressed","true");timer=setInterval(()=>{if(num("t")>=num("n")){stop();return}el("t").value=num("t")+1;draw()},400/num("speed"));draw()}
function preset(name){const p=presets[name];if(!p)return;stop();["a","b","x"].forEach((id,i)=>el(id).value=p[i]);el("y").value=(1-p[2]).toFixed(2);el("t").value=0;rebuild()}
["a","b","x","y"].forEach(id=>el(id).addEventListener("input",()=>{if(id==="x")el("y").value=(1-num("x")).toFixed(2);if(id==="y")el("x").value=(1-num("y")).toFixed(2);el("preset").value="custom";rebuild()}));
["n","walkers","mc"].forEach(id=>el(id).addEventListener("input",rebuild));el("seed").addEventListener("change",rebuild);
el("t").addEventListener("input",draw);el("speed").addEventListener("input",()=>{const running=timer!==null;stop();draw();if(running)play()});
el("preset").addEventListener("change",()=>preset(el("preset").value));el("play").onclick=play;
el("prev").onclick=()=>{stop();el("t").value=Math.max(0,num("t")-1);draw()};el("next").onclick=()=>{stop();el("t").value=Math.min(num("n"),num("t")+1);draw()};
el("reset").onclick=()=>{stop();el("n").value=40;el("speed").value=1;el("walkers").value=1000;el("seed").value=42;el("mc").checked=true;el("motion").checked=true;el("preset").value="ergodic";preset("ergodic")};
el("theme").onclick=()=>{const light=document.documentElement.dataset.theme!=="light";document.documentElement.dataset.theme=light?"light":"dark";el("theme").textContent=light?"Dark theme":"Light theme";el("theme").setAttribute("aria-pressed",String(light))};
el("csv").onclick=()=>{const {exact,sim}=model;const lines=["step,exact_A,exact_B"+(sim?",simulated_A,simulated_B":"")];exact.forEach((v,i)=>lines.push([i,v,1-v,...(sim?[sim[i],1-sim[i]]:[])].join(",")));const url=URL.createObjectURL(new Blob([lines.join("\n")+"\n"],{type:"text/csv"}));const a=document.createElement("a");a.href=url;a.download="markov-trajectory.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
rebuild();animation=requestAnimationFrame(animate);
