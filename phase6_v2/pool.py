"""One CPU simulation per process, no torch imports required in children."""
import multiprocessing as mp
import os

from .sim import worker


class SimPool:
    def __init__(self, size):
        self.size = size
        self.jobs = []

    def __enter__(self):
        ctx = mp.get_context("spawn")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        try:
            for wid in range(self.size):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=worker, args=(child, wid))
                p.start()
                child.close()
                self.jobs.append((p, parent))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def alive_count(self):
        return sum(1 for p, _ in self.jobs if p.is_alive())

    def exchange(self, tag, args):
        if not 0 < len(args) <= self.size:
            raise ValueError("Invalid batch")
        peers = self.jobs[:len(args)]
        for (_, pipe), item in zip(peers, args):
            pipe.send((tag, item))
        replies = []
        for p, pipe in peers:
            if not pipe.poll(900):
                raise TimeoutError(f"Simulator {p.pid} timeout on {tag}")
            ok, value = pipe.recv()
            if not ok:
                raise RuntimeError(value)
            replies.append(value)
        return replies

    def __exit__(self, *exc):
        for _,pipe in self.jobs:
            try:
                pipe.send(("close",None))
            except (OSError, EOFError):
                pass
            pipe.close()
        for p,_ in self.jobs:
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join()
