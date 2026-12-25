"""Frozen demand suites, corridor ablation, and previously unseen incidents."""
from datetime import datetime,timezone
from xml.etree import ElementTree as ET
import csv,sys,multiprocessing as mp
from scripts.evaluate_v2 import ROOT,TrafficEnv,_run_episode,_git_commit,_sumo_version
from scripts.phase1 import SUITES
from scripts.make_demand import generate_route_file

P3 = ("p3_ippo","p3_ippo_coop","p3_mappo")
P4 = ("p4_mappo",)
STRESS = ("bus_stop","surge","motorcycles","rain")


def generate(duration_sec: int = 2700):
    env = TrafficEnv()
    folder = ROOT / "sumo_net/demand/stress"
    folder.mkdir(exist_ok=True)
    for seed in range(300, 305):
        for case in STRESS:
            file = folder / f"{case}_{seed}.rou.xml"
            generate_route_file("mixed", seed, file, env._route_table, duration_sec=duration_sec)
            tree = ET.parse(file)
            root = tree.getroot()
            if case == "rain":
                for v in root.findall("vType"):
                    v.set("maxSpeed", str(round(float(v.get("maxSpeed")) * 0.65, 3)))
                    v.set("accel", str(round(float(v.get("accel")) * 0.7, 3)))
            for i, v in enumerate(root.findall("vehicle")):
                t = float(v.get("depart"))
                if case == "motorcycles" and v.get("type") != "ambulance" and i % 3:
                    v.set("type", "two_wheeler")
                if case == "surge" and t > 180:
                    v.set("depart", str(round(t - min(t - 180, 240) * 0.6, 3)))
                if case == "bus_stop" and v.get("type") == "bus" and (120 < t < duration_sec - 300) and (i % 2 == 0):
                    edge = v.find("route").get("edges").split()[0]
                    edge_len = float(env._net.getEdge(edge).getLength())
                    end_pos = max(25.0, min(edge_len - 25.0, 140.0))
                    v.set("departLane", "0")
                    ET.SubElement(v, "stop", lane=edge + "_0", endPos=f"{end_pos:.1f}", duration="45")
            tree.write(file, encoding="utf-8")
    for case in ("mixed", "rush_asymmetric", "ambulance_frequent", "peak"):
        for seed in range(400, 405):
            generate_route_file(case, seed, folder / f"{case}_{seed}.rou.xml", env._route_table, duration_sec=duration_sec)


def run(job):
    names = {"randomized":("p5_ippo",),"unseen":("fixed","actuated","maxpressure_live","ippo_live","p2_ippo_live","p2_ippo_coop_live",*P3,*P4),"phase3":P3,"phase4":P4,"ablation":tuple(n+"_advisory" for n in P3),
             "stress":("fixed","actuated","maxpressure_live","p2_ippo_live",*P3,*P4)}[job]
    suites = SUITES
    if job=="stress":
        generate()
        suites = [("stress",STRESS,range(300,305),900)]
    if job=="unseen":
        env = TrafficEnv()
        folder = ROOT/"sumo_net/demand/stress"
        folder.mkdir(exist_ok=True)
        scenarios = ("mixed","rush_asymmetric","ambulance_frequent","peak")
        for case in scenarios:
            for seed in range(400,405):
                generate_route_file(case,seed,folder/f"{case}_{seed}.rou.xml",env._route_table,duration_sec=600)
        suites = [("stress",scenarios,range(400,405),900)]
    if job=="randomized":
        suites = [*SUITES, ("stress",STRESS,range(300,305),900),
                  ("stress",("mixed","rush_asymmetric","ambulance_frequent","peak"),range(400,405),900)]
    prefix = (job+datetime.now(timezone.utc).isoformat(),_git_commit(),_sumo_version())
    tasks = [(*prefix,h,seed,n,sc,split) for split,scs,seeds,h in suites for sc in scs for seed in seeds for n in names]
    out = ROOT/"results/final"
    out.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(10) as pool,(out/f"{job}.csv").open("w",newline="") as f:
        for i,row in enumerate(pool.imap_unordered(_run_episode,tasks)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            f.flush()
            if i%10==9:
                print(job,i+1,len(tasks),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
