"""Read-only integration checks. No training, gradient or saved parameter updates."""
import copy
import io
import json
import time
from tempfile import TemporaryDirectory

import numpy as np
import torch

from env.v2_network import V2NetworkRegistry
from .sim import schedule, translate
from .features import FIELDS, adjacency, ambulance_dim
from .pool import SimPool
from .policy import CooperativeMAPPO, WIDTH, advantages, batch, choose, objective
from .runner import collect, contract, release, META, validation_metrics


@torch.inference_mode()
def verify(profile, dt, full_hour=False):
    start_time = time.monotonic()
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    metadata = META.read_bytes()
    hold = json.loads(metadata)
    if hold.get("training_started") is not False or hold.get("awaiting_phase_1_to_5_approval") is not True:
        raise PermissionError("Pre-release verification expects the existing training hold")
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA in the project virtual environment")
    from .policy import configure_precision
    configure_precision()
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    assert len(FIELDS) == 40 and len(schedule("train")) == 110 and len(schedule("val")) == 20
    assert not set(schedule("train")) & set(schedule("val"))
    assert max(s for _,s in schedule("val")) < 15
    try:
        release({"owner_approved":False},False)
    except PermissionError:
        pass
    else:
        raise AssertionError("Launch interlock failed")
    with TemporaryDirectory(prefix="traffic_verify_") as tmp, SimPool(2) as pool:
        cfg = {"profile":profile,"dt":dt,"routes":tmp}
        jobs = [("ambulance_frequent",0),("ped_school",0)]
        first = pool.exchange("start",[(*j,"train",profile,dt,tmp) for j in jobs])
        dim = first[0][0].shape[1]
        spec = contract(profile,dt,dim)
        model = CooperativeMAPPO(dim,adjacency(V2NetworkRegistry())).eval()
        cloud = copy.deepcopy(model).to(device)
        start = {k:v.clone() for k,v in cloud.state_dict().items()}
        states = torch.zeros(1,12,WIDTH)
        cpu,cv,_ = model(batch(first,"cpu"),states)
        gpu,gv,_ = cloud(batch(first,device),states.to(device))
        torch.testing.assert_close(cpu.probs,gpu.probs.cpu(),rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(cv,gv.cpu(),rtol=1e-4,atol=1e-5)
        zero = np.zeros((6,24),dtype=bool)
        forced = (first[0][0],[],zero)
        cmd = choose(cloud,[forced],states[:,:6].to(device),True)[0][0]
        assert set(translate(cmd,zero).values()) == {None}
        try:
            translate([0]*6,zero)
        except ValueError:
            pass
        else:
            raise AssertionError("Forbidden command accepted")
        # Shape and likelihood checks only. No optimizer is created.
        steps = 720 if full_hour else 30
        rows,data = collect(pool,cloud,jobs,"train",cfg,device,steps=steps)
        frames,hidden,acts,logs,values,rewards,boot,active = data
        assert len(frames)==steps and active.any() and all(r["time"]==steps*5 for r in rows)
        flat = [frame for step in frames for frame in step]
        packed = batch(flat,device)
        assert packed[1].shape[0] > 0 and packed[1].shape[1]==ambulance_dim()
        dist,pred,_ = cloud(packed,hidden[0])
        assert not dist.probs[:,: ,:8].any()
        torch.testing.assert_close(pred,values.flatten(0,1),atol=1e-5,rtol=1e-4)
        adv,ret = advantages(rewards,values,boot)
        loss = objective(cloud,packed,hidden[0],*(x.flatten(0,1) for x in
                         (acts,logs,adv,ret,active)))
        assert torch.isfinite(loss) and not loss.requires_grad
        assert all(r["reconciled"] for r in rows)
        assert sum(r["priority_requests"] for r in rows)>0
        assert all(torch.equal(v,cloud.state_dict()[k]) for k,v in start.items())
        buf = io.BytesIO()
        torch.save({"spec":spec,"model":cloud.state_dict()},buf)
        buf.seek(0)
        saved = torch.load(buf,weights_only=True,map_location="cpu")
        assert saved["spec"]==spec
        model.load_state_dict(saved["model"])
        vrows,_ = collect(pool,cloud,[("ped_station",10)],"val",cfg,device,steps=720 if full_hour else 6)
        assert vrows[0]["reconciled"]
        assert all(torch.equal(v,cloud.state_dict()[k]) for k,v in start.items())
        assert META.read_bytes()==metadata and contract(profile,dt,dim)==spec
        assert np.isfinite(validation_metrics(rows+vrows)["cost"])
        unsafe = any(r["violations"] for r in rows+vrows)
        print(json.dumps({"integration":"FAIL" if unsafe else "PASS","release":"HELD","updates":0,
              "seconds":round(time.monotonic()-start_time,3),
              "peak_cuda_bytes":torch.cuda.max_memory_allocated(),
              "cpu_gpu_max_probability_diff":float((cpu.probs-gpu.probs.cpu()).abs().max()),
              "cpu_gpu_max_value_diff":float((cv-gv.cpu()).abs().max()),
              "hashes":spec["hashes"],
              "gpu":torch.cuda.get_device_name(0),"dt":dt,"profile":profile,
              "features":len(FIELDS),"local_width":dim,"ambulance_width":ambulance_dim(),
              "ambulance_records":len(packed[1]),"diagnostics":rows+vrows},indent=2))
        if any(r["violations"] for r in rows+vrows):
            raise RuntimeError("Simulator safety flags during verification. Inspect diagnostics.")
