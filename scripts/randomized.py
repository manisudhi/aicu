"""Seeded training-only variations. Frozen test routes are never modified."""
import random
from xml.etree import ElementTree as ET
from env.config import ROOT,SCENARIOS
from scripts.make_demand import generate_route_file


def prepare():
    from env.traffic_env import TrafficEnv
    env=TrafficEnv()
    folder=ROOT/"sumo_net/tmp/randomized"
    folder.mkdir(exist_ok=True,parents=True)
    for scenario in SCENARIOS:
        for seed in range(4):
            rng=random.Random(f"train-only:{scenario}:{seed}")
            path=folder/f"{scenario}_{seed}.rou.xml"
            generate_route_file(scenario,seed,path,env._route_table,duration_sec=900)
            tree=ET.parse(path)
            for vt in tree.findall("vType"):
                if vt.get("id")!="ambulance":
                    for key in ("accel","maxSpeed"):
                        vt.set(key,str(round(float(vt.get(key))*rng.uniform(.78,1.08),3)))
            factor=rng.uniform(.5,.95)
            start=rng.uniform(80,220)
            bike=rng.uniform(0,.4)
            for v in tree.findall("vehicle"):
                t=float(v.get("depart"))
                v.set("depart",str(round(t-max(0,min(180,t-start))*(1-factor),3)))
                if v.get("type")=="bus" and rng.random()<.25:
                    v.set("departLane","0")
                    ET.SubElement(v,"stop",lane=v.find("route").get("edges").split()[0]+"_0",
                                  endPos="150",duration=str(rng.randint(15,65)))
                elif v.get("type") in ("car","auto_rickshaw") and rng.random()<bike:
                    v.set("type","two_wheeler")
            tree.write(path,encoding="utf8")
