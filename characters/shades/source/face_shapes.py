"""Takes the base mesh's ready-made muscle movements and re-fits them to his face.

Each movement says how far every point of the *plain* head travels. His head has other proportions, so each
travel is stretched and turned the same way the skin around that point was in stage 1."""
import glob
import numpy as np
from scipy.spatial import cKDTree
from common import *
from base_mesh import BODY, base, human, add
from stage1_fit import EYE, EYE_R, RACE, TARGETS, vertex_normals

UNITS = "expression/units/caucasian/"


def names():
    return sorted(os.path.basename(p)[:-10] for p in glob.glob(os.path.join(DATA, "targets", UNITS, "*.target.gz")))


def local_stretch(a, b, faces):
    """For each point the 3x3 matrix that best turns the plain head's surroundings into his."""
    n = len(a)
    tri = np.array([t for f in faces for t in ([f[0], f[1], f[2]], [f[0], f[2], f[-1]])])
    na, nb = vertex_normals(a, tri), vertex_normals(b, tri)
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    da, db = a[j] - a[i], b[j] - b[i]
    A, B = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    np.add.at(A, i, da[:, :, None] * da[:, None]); np.add.at(B, i, db[:, :, None] * da[:, None])
    s = np.maximum(np.trace(A, axis1=1, axis2=2), 1e-12)
    grow = np.sqrt(np.maximum(np.trace(B, axis1=1, axis2=2), 1e-12) / s)
    A += na[:, :, None] * na[:, None] * s[:, None, None]
    B += nb[:, :, None] * na[:, None] * (s * grow)[:, None, None]
    M = B @ np.linalg.inv(A + np.eye(3) * s[:, None, None] * 1e-3)
    for _ in range(6):                                            # neighbours agree with each other
        t, c = np.zeros_like(M), np.zeros(n)
        np.add.at(t, i, M[j]); np.add.at(c, i, 1)
        M = .4 * M + .6 * t / np.maximum(c, 1)[:, None, None]
    return M


def units():
    """{name: travel of every sculpt point}, in metres."""
    fit = np.load(os.path.join(BUILD, "1_fit.npz"))
    v, raw = fit["v"], fit["raw"][:BODY]
    faces = [f for f in base()[1] if max(f) < BODY]
    M = local_stretch(raw, v, faces)
    size = raw[234, 2] - raw[747, 2]
    plain = human(RACE, TARGETS)
    k = size / (plain[234, 2] - plain[747, 2])
    ids = np.load(os.path.join(BUILD, "2_base_ids.npy"))
    new = np.full(len(plain), -1); new[ids] = np.arange(len(ids))
    F = [[new[i] for i in f] for f in faces if min(new[f]) >= 0]
    ob = mesh("tmp_units", v[ids], F)
    m = ob.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 2

    def fine(co):
        set_coords(ob, co)
        e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        a = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", a)
        return a.reshape(-1, 3).astype(float)
    rest = fine(v[ids])
    out = {}
    for n in names():
        d = np.zeros((len(plain), 3))
        add(d, UNITS + n, 1.)
        d = np.stack([d[:, 0], -d[:, 2], d[:, 1]], -1) * .1 * k
        d = np.einsum("nij,nj->ni", M, d[:BODY])
        bpy.context.view_layer.update()
        out[n] = (fine((v + d)[ids]) - rest).astype(np.float32)
    bpy.data.objects.remove(ob)
    return out


if __name__ == "__main__":
    reset()
    u = units()
    np.savez_compressed(os.path.join(BUILD, "7_units.npz"), **u)
    for n, d in u.items():
        print(f"{n:32s} largest move {np.linalg.norm(d, axis=1).max() * 1000:5.1f} mm")
