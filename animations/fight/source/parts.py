"""Sculpt body parts (several at once) and keep the results in build/, so only changed parts are redone.

    python parts.py hero            every hero part
    python parts.py hero head hair  just these"""
import importlib, sys, time
from concurrent.futures import ProcessPoolExecutor
from kit import *

MODULES = dict(hero=("hero_head", "hero_body"), rival=("rival",))


def table(kind):
    T = {}
    for m in MODULES[kind]:
        try:
            T.update(importlib.import_module(m).PARTS)
        except ModuleNotFoundError as e:
            if e.name != m:
                raise
    return T


def make(job):
    kind, name = job
    t = time.time()
    P = table(kind)[name]()
    n = len(P["v"])
    out = dict(v=P["v"].astype(np.float32), f=P["f"].astype(np.int32), col=np.clip(P["col"], 0, 4).astype(np.float32),
               rough=np.broadcast_to(P["rough"], n).astype(np.float32), metal=np.broadcast_to(P.get("metal", 0.), n).astype(np.float32),
               bump=np.broadcast_to(P.get("bump", 0.), n).astype(np.float32), glow=np.broadcast_to(P.get("glow", 0.), n).astype(np.float32),
               uv=np.broadcast_to(P.get("uv", np.zeros((1, 2))), (n, 2)).astype(np.float32),
               mat=P.get("mat", "std"), bones=np.array(P["bones"]), blend=P.get("blend", .05))
    if "rigid" in P:
        out["rigid_bone"], out["rigid"] = P["rigid"][0], np.broadcast_to(P["rigid"][1], n).astype(np.float32)
    if "groups" in P:
        out["groups"], out["group_names"] = P["groups"].astype(np.int32), np.array(["|".join(g) for g in P["group_names"]])
    np.savez(f"{BUILD}/{kind}_{name}.npz", **out)
    return f"{kind}/{name}: {n} vertices, {time.time() - t:.1f} s"


if __name__ == "__main__":
    kind, names = sys.argv[1], sys.argv[2:]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(make, [(kind, n) for n in names or table(kind)]):
            print(r, flush=True)
