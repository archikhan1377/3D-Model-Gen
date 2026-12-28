"""Stage 9: write Shades.blend, Shades.glb and his voice as MP3, then open the GLB again and compare it with the original."""
import json, struct, subprocess
import numpy as np
from common import *
from stage6_finish import see_through
from stage7_rig import SLIDERS
from stage8_perform import FPS, VOICE, curves


def bounds():
    bpy.context.view_layer.update()
    P = np.vstack([coords(o) @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation) for o in bpy.data.objects if o.type == "MESH"])
    return P.min(0), P.max(0)


def slider_tracks():
    """{clip: (times, {slider: value at each frame})}"""
    out = {}
    for act in bpy.data.actions:
        f = np.arange(int(act.frame_start), int(act.frame_end) + 1)
        c = {c.data_path[2:-2]: c for c in curves(act) if c.data_path.startswith('["')}
        out[act.name] = f / FPS, {n: np.clip([c[n].evaluate(float(i)) for i in f], 0, 1) for n in SLIDERS}
    return out


def add_faces(path, tracks):
    """Blender's exporter knows bones but not our sliders, so write the face movement into the file ourselves."""
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    j = json.loads(raw[20:20 + n])
    data = bytearray(raw[20 + n + 8:])

    def accessor(a, kind):
        while len(data) % 4:
            data.append(0)
        b = np.asarray(a, np.float32).tobytes()
        j["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(b)))
        data.extend(b)
        j["accessors"].append(dict(bufferView=len(j["bufferViews"]) - 1, componentType=5126, count=len(a), type=kind, min=[float(np.min(a))], max=[float(np.max(a))]))
        return len(j["accessors"]) - 1
    for an in j["animations"]:
        times, vals = tracks[an["name"]]
        t, seen = accessor(times, "SCALAR"), {}
        an["channels"] = [c for c in an["channels"] if c["target"]["path"] != "weights"]
        for i, node in enumerate(j["nodes"]):
            names = j["meshes"][node["mesh"]].get("extras", {}).get("targetNames") if "mesh" in node else None
            if not names:
                continue
            key = tuple(names)
            if key not in seen:
                out = accessor(np.stack([vals[k] for k in names], -1).ravel(), "SCALAR")
                an["samplers"].append(dict(input=t, output=out, interpolation="LINEAR"))
                seen[key] = len(an["samplers"]) - 1
            an["channels"].append(dict(sampler=seen[key], target=dict(node=i, path="weights")))
    while len(data) % 4:
        data.append(0)
    j["buffers"][0]["byteLength"] = len(data)
    s = json.dumps(j, separators=(",", ":")).encode()
    s += b" " * (-len(s) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(s) + 8 + len(data)) + struct.pack("<I4s", len(s), b"JSON") + s + struct.pack("<I4s", len(data), b"BIN\0") + data)
    return j


SOUNDS = {"Bangali": ("bangali.wav", "voice_bangali.mp3"), "Talk": ("line.wav", "voice.mp3")}
SHOW = ["Bangali", "Talk", "Peek", "Wow", "Idle"]


def timeline():
    """Put all clips one after another, melting into each other, with his voice in the right places. Press space and he does everything."""
    s, rig = bpy.context.scene, bpy.data.objects["RIG_Shades"]
    ad, melt = rig.animation_data, 12
    ad.action = None
    under, over = ad.nla_tracks.new(), ad.nla_tracks.new()
    under.name, over.name = "Show A", "Show B"
    ed = s.sequence_editor_create()
    s.timeline_markers.clear()
    at = 0
    for i, n in enumerate(SHOW):
        act = bpy.data.actions["AN_Shades_" + n]
        long = int(act.frame_end - act.frame_start)
        st = (over if i % 2 else under).strips.new(n, at, act)
        st.name, st.extrapolation, st.blend_type = n, "HOLD_FORWARD" if i == len(SHOW) - 1 else "NOTHING", "REPLACE"
        if i % 2:                                                        # the upper track fades in and out over the lower one
            st.blend_in, st.blend_out = melt, melt
        s.timeline_markers.new(n, frame=at)
        if n in SOUNDS:
            ed.strips.new_sound(n, os.path.join(OUT, SOUNDS[n][1]), 1, at).sound.pack()
        at += long - melt
    s.frame_start, s.frame_end = 0, at + melt
    s.sync_mode = "AUDIO_SYNC"                                           # a slow computer skips pictures, never sound
    s.render.resolution_x, s.render.resolution_y = 1080, 1350
    s.cycles.samples, s.cycles.preview_samples = 64, 24
    s.cycles.use_denoising = s.cycles.use_preview_denoising = True
    s.frame_set(0)


def run():
    glb = os.path.join(OUT, "Shades.glb")
    load("8_perform")
    rig = bpy.data.objects["RIG_Shades"]
    tracks = slider_tracks()
    rig.animation_data.action = None
    for n in SLIDERS:
        rig[n] = 0.
    for p in rig.pose.bones:
        p.location, p.rotation_euler = (0, 0, 0), (0, 0, 0)
    bpy.context.view_layer.update()
    obs = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in obs:                                                       # finish off helpers the exporter can't store
        for m in [m for m in o.modifiers if m.type != "ARMATURE"]:
            select(o); bpy.ops.object.modifier_apply(modifier=m.name)
    want = bounds(), sum(tris(o) for o in obs), len(obs)
    select(rig, *obs)
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_yup=True, export_apply=False, export_image_format="AUTO",
                              export_cameras=False, export_lights=False, export_vertex_color="NONE", export_extras=False,
                              export_skins=True, export_def_bones=False, export_morph=True, export_morph_normal=True, export_try_sparse_sk=True,
                              export_animations=True, export_animation_mode="ACTIONS", export_force_sampling=True, export_morph_animation=False,
                              export_optimize_animation_size=True)
    j = add_faces(glb, tracks)
    clips = sorted(a["name"] for a in j["animations"])
    assert clips == sorted(tracks), clips
    reset()
    bpy.ops.import_scene.gltf(filepath=glb)
    got = [o for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith("Icosphere")]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for p in arm.pose.bones:
        p.matrix_basis.identity()
    assert len(got) == want[2] and abs(sum(tris(o) for o in got) - want[1]) < want[1] * .002, (len(got), want[2], sum(tris(o) for o in got), want[1])
    assert all(o.data.materials and o.data.materials[0] for o in got), "a piece lost its material"
    skin = next(o for o in got if o.name.startswith("SM_Head_Skin"))
    assert {k.name for k in skin.data.shape_keys.key_blocks} >= set(SLIDERS), "a face slider went missing"
    print(f"[9] Shades.glb: {os.path.getsize(glb) / 1e6:.1f} MB, {want[1]:,} triangles, {want[2]} pieces, {len(SLIDERS)} face shapes, clips {', '.join(c[10:] for c in clips)}, reopened OK")
    for wav, mp3 in SOUNDS.values():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(VOICE, wav), "-c:a", "libmp3lame", "-q:a", "3", os.path.join(OUT, mp3)], check=True)
    load("8_perform")
    for m in bpy.data.materials:
        if m.name.startswith("MAT_Ink"):
            see_through(m)
    timeline()
    for im in bpy.data.images:
        if im.source == "FILE" and im.filepath:
            im.filepath = "//textures/" + os.path.basename(bpy.path.abspath(im.filepath))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "Shades.blend"), compress=True, relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "Shades.blend"))
    for im in bpy.data.images:
        if im.source == "FILE":
            assert os.path.exists(bpy.path.abspath(im.filepath)) and im.size[0] > 0, im.filepath
    print(f"[9] Shades.blend: {os.path.getsize(os.path.join(OUT, 'Shades.blend')) / 1e6:.1f} MB, {len(bpy.data.actions)} clips on a {bpy.context.scene.frame_end / FPS:.0f} s timeline")


if __name__ == "__main__":
    run()
