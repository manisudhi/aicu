"""Render a deterministic three-minute walkthrough from real SUMO ticks."""
import json
import torch
from scripts.evaluate_v2 import ROOT,TrafficEnv,_make_controller,JUNCTIONS


def record(name):
    data=[]
    env=TrafficEnv(scenario="amb_multi_junction",seed=0,split="multi_amb",horizon=600,
                   sublane="p3" if name=="p3_ippo" else False)
    try:
        obs,info=env.reset()
        ctrl,_=_make_controller(name,env)
        ctrl.reset()
        if name=="actuated":
            env.set_sumo_actuated(True)
        nodes={j:env._traci.junction.getPosition(j) for j in JUNCTIONS}
        def tick(e):
            m=e._metrics
            wait=sum(m.veh_pax[k]*v for k,v in m.veh_stopped.items())/max(1,sum(m.veh_pax.values()))
            vehicles=[{k:v[k] for k in ("x","y","type")} for v in e.snapshot()["vehicles"]]
            data.append(dict(t=e.sim_time,nodes=nodes,frame=dict(vehicles=vehicles),metrics=e.get_metrics(),
                             wait=wait,decision=info.get("corridor",{}),actions=actions))
        env.set_tick_callback(tick)
        for _ in range(120):
            actions=ctrl.act(obs,info)
            obs,_,_,info=env.step(actions)
    finally:
        env.close()
    return data


HEADER = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Corridor lab</title>
<style>
*{box-sizing:border-box}body{background:#091522;color:#ebf3ff;font:16px system-ui;margin:3vw}small,footer{color:#99b1ce}h1{font-size:clamp(28px,4vw,48px);margin:8px 0}button,select{color:inherit;background:#18304a;padding:12px;border:1px solid #38516b;border-radius:9px;font:inherit;cursor:pointer;margin:3px}button:hover,#go{color:#052024;background:#53ead3}main{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:18px 0}article{background:#102137;border:1px solid #264565;border-radius:16px;overflow:hidden;padding:16px}h2{margin:0;font-size:20px}canvas{width:100%;background:#091522;border-radius:10px}b,strong{color:#5be6d4}pre{white-space:pre-wrap;line-height:1.7;font-size:14px}#time{float:right}footer{font-size:14px}@media(max-width:780px){main{grid-template-columns:1fr}}
</style>
"""

DRAW_CODE = r"""const $=id=>document.getElementById(id),panels=document.querySelector('main')
for(let i=0;i<2;i++)panels.insertAdjacentHTML('beforeend','<article><h2></h2><p></p><canvas width="800" height="420"></canvas><pre></pre></article>')
function draw(d,i){
 const panel=panels.children[i],ctx=panel.querySelector('canvas').getContext('2d'),m=d.metrics
 panel.querySelector('p').textContent='Wait '+d.wait.toFixed(1)+' s   ·   Ambulance delay '+m.ambulance_delay.toFixed(1)+' s   ·   Arrivals '+m.throughput
 const points=Object.values(d.nodes),xs=points.map(p=>p[0]),ys=points.map(p=>p[1])
 const X=x=>224+352*(x-Math.min(...xs))/(Math.max(...xs)-Math.min(...xs)),Y=y=>263-106*(y-Math.min(...ys))/(Math.max(...ys)-Math.min(...ys))
 ctx.clearRect(0,0,800,420)
 for(const [a,b] of [[1,2],[2,3],[4,5],[5,6],[1,4],[2,5],[3,6]]){
 const [x,y]=d.nodes['J'+a],[u,v]=d.nodes['J'+b]
 ctx.strokeStyle='#25445d';ctx.lineWidth=12;ctx.beginPath();ctx.moveTo(X(x),Y(y));ctx.lineTo(X(u),Y(v));ctx.stroke()}
 ctx.strokeStyle='#20384d';ctx.lineWidth=10
 for(const [j,[x,y]] of Object.entries(d.nodes)){
 const u=X(x),v=Y(y);ctx.beginPath();ctx.moveTo(u,v);ctx.lineTo(u,v+(+j[1]<=3?-110:110));ctx.stroke()
 if(!['J2','J5'].includes(j)){ctx.beginPath();ctx.moveTo(u,v);ctx.lineTo(u+(+j[1]%3===1?-178:178),v);ctx.stroke()}}
 for(const v of d.frame.vehicles){
 const amb=v.type==='ambulance'
 ctx.fillStyle=amb?'#ff556d':v.type==='bus'?'#ffc05c':'#b3c7da';ctx.beginPath();ctx.arc(X(v.x),Y(v.y),amb?8:3,0,7);ctx.fill()}
 let lines=[]
 for(const [j,[x,y]] of Object.entries(d.nodes)){
 const r=d.decision[j],active=r&&r.forced!==null
 ctx.fillStyle='#fff';ctx.font='bold 18px system-ui';ctx.fillText(j,X(x)+16,Y(y)-18)
 if(!r)continue
 if(active||r.requests.length){ctx.strokeStyle='#53ead3';ctx.lineWidth=active?5:1;ctx.beginPath();ctx.arc(X(x),Y(y),22,0,7);ctx.stroke()}
 const q=r.requests.find(a=>a.phase===r.forced)||r.requests[0]
 lines.push(j+'  '+['EW','NS','EW right','NS right'][d.actions[j]]+' · '+(r.direct?'PRIORITY':active?'PRE-CLEAR':q?'WATCH':'POLICY')+(q?' · '+q.hop+' ahead · ETA '+q.eta+'s / clear '+q.clear+'s':''))}
 panel.querySelector('pre').textContent=lines.join('\n')||'Passenger delay '+m.avg_passenger_wait.toFixed(1)+' s · Queue '+m.queue
}
"""

BODY = """
<style>body{margin:2vh 3vw}main{margin:10px 0}h1{font-size:31px}article{padding:14px}canvas{max-height:36vh}pre{font-size:14px;line-height:1.4;margin:6px 0;min-height:120px}#caption{font-size:21px;line-height:1.35;min-height:60px}input{width:65%;accent-color:#53ead3}footer{margin-bottom:5px}</style>
<b id="time"></b><small>PS-03 &nbsp; / &nbsp; SUMO REPLAY &nbsp; / &nbsp; MULTI-JUNCTION · SEED 0</small>
<h1>Can six junctions clear a route together?</h1>
<div id="caption"></div><main></main>
<footer>Red dots show ambulances. Gold dots show buses. Teal rings show priority or an advance request. Wait and delay are cumulative means in seconds.</footer>
<button id="toggle">Play</button> <input type="range" min="0" max="599" value="0" id="seek"> <b>3 min</b>
<script>
"""

FOOTER = """
const captions=[
'Six junctions share a road network. Both simulations receive identical trips at identical departure times.',
'The left side uses SUMO’s actuated signals. The right side uses six agents sharing one IPPO policy and an emergency scheduler.',
'Each approach is split into twelve cells. The agents can distinguish a dense group of motorcycles from a bus occupying much of the road.',
'The clearance model estimates how quickly slow vehicles within 25 metres can cross under a sustained green.',
'WATCH means an ambulance is approaching a future junction. The ETA includes estimated travel time along the connecting roads.',
'PRE-CLEAR requests an early green when the predicted queue threatens the arrival window. Immediate priority takes precedence.',
'When ambulances compete, the scheduler groups compatible movements and sequences conflicting requests. Yellow and all-red intervals still apply.',
'New trips stop after 300 simulation seconds. The remaining traffic has another 300 seconds to clear. This replay is one example.',
'Across 20 fresh cases, stopped wait averaged 26.74 seconds with corridor IPPO and 49.71 seconds with actuated control.',
'Across those same cases, ambulance delay averaged 10.51 seconds with corridor IPPO and 70.27 seconds with actuated control.',
'Phase 2 IPPO with priority reached 9.06 seconds of ambulance delay. Its commuter wait was 27.15 seconds. The choice involves a trade-off.',
'These are simulation results from one training seed. The next experiment should test selective pre-clearing across more training seeds.'
]
panels.children[0].querySelector('h2').textContent='Actuated signals'
panels.children[1].querySelector('h2').textContent='IPPO · predictive corridor'
let index=0,timer
function show(i){index=i;frames[i].forEach(draw);$('caption').textContent=captions[Math.floor(i/50)];$('time').textContent=(i+1)+' / 600 s';$('seek').value=i}
function stop(){clearInterval(timer);timer=null;$('toggle').textContent='Play'}
$('toggle').onclick=()=>{if(timer)return stop();if(index>=599)show(0);$('toggle').textContent='Pause';timer=setInterval(()=>index<599?show(index+1):stop(),300)}
$('seek').oninput=e=>show(+e.target.value)
show(0)
</script></html>
"""


def render_walkthrough_html(frames) -> str:
    frames_json = json.dumps(frames, separators=(",", ":")).replace("</", r"<\/")
    return HEADER + BODY + DRAW_CODE + "const frames=" + frames_json + ";" + FOOTER


if __name__ == "__main__":
    torch.set_num_threads(1)
    frames = list(zip(record("actuated"), record("p3_ippo")))
    assert len(frames) == 600
    (ROOT / "results/final/walkthrough.html").write_text(render_walkthrough_html(frames), encoding="utf8")
