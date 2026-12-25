"""Inference adapter for a validated, explicitly released v2 model."""
import hashlib
from pathlib import Path
import torch

from .policy import WIDTH, CooperativeMAPPO, choose
from .runner import contract
from .sim import Observer, translate


class LivePolicy:
    def __init__(self, env, artifact, approved_sha256, device="cuda:0"):
        from .policy import configure_precision
        configure_precision()
        path = Path(artifact)
        if hashlib.sha256(path.read_bytes()).hexdigest() != approved_sha256.lower():
            raise ValueError("Unexpected checkpoint digest")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if saved.get("steps",0) <= 0 or "validation" not in saved:
            raise ValueError("Expected a validated candidate, not a recovery file")
        if spec != contract(env.vtypes_profile,env.dt,spec["features"]):
            raise ValueError("Model, source, schema or physics mismatch")
        self.model = CooperativeMAPPO(spec["features"],spec["adjacency"])
        self.model.load_state_dict(saved["model"], strict=True)
        self.device = device
        self.model.to(device).eval()
        self.spec = spec
        self.reset(env)

    def reset(self, env):
        if env.action_mode != "new_16p" or list(env.allowed_phases) != self.spec["eligible"]:
            raise ValueError("Set the verified action mode before reset")
        if env.vtypes_profile != self.spec["profile"] or env.dt != self.spec["dt"]:
            raise ValueError("Runtime physics mismatch")
        self.obs = Observer(env)
        self.hidden = torch.zeros(1,6,WIDTH,device=self.device)

    @torch.inference_mode()
    def decide(self, env):
        frame, flags, state = self.obs.read(env)
        commands, _, _, self.hidden = choose(self.model,[frame],self.hidden,True)
        return translate(commands[0],frame[-1]), flags, state
