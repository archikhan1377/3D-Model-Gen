# Pip the forager

![Pip waving, walking and seen from behind](preview.png)

An original, game-ready character: a small mushroom forager, 94 cm tall.
Pip is modelled, textured, rigged and animated entirely by the scripts in `source/`.

## Which file do I need?

| File | Use it for |
|---|---|
| `Pip.glb` | Godot, Unity (with the glTFast package), web pages. One file with everything inside. |
| `Pip.fbx` | Unreal, Unity. Also needs `textures/T_Pip_ORM.png` (see below). |
| `Pip.blend` | Opening and changing Pip in Blender. Keep it next to `textures/`. |
| `textures/` | The three images that colour Pip, 2048 x 2048 each. |
| `viewer.html` | A 3D viewer. Run `python -m http.server` in this folder, then open `localhost:8000/viewer.html`. |

## Facts

| | |
|---|---|
| Triangles | 12,368 (budget was 15,000) |
| Materials | 1, shared by all five pieces |
| Bones | 33, with at most 4 pulling on any point |
| Animations | `AN_Pip_Idle` (3 s, loops), `AN_Pip_Walk` (0.8 s, loops), `AN_Pip_Wave` (2 s, plays once) |
| Origin | On the floor, between the feet |

## Putting Pip in a game

- **Moving:** the walk plays on the spot, and your game moves Pip. At **0.25 metres per second** the feet
  don't slide. To go faster, speed the animation up by the same amount.
- **Collisions:** use a simple capsule, 0.94 m tall with a 0.18 m radius. The hat is wider and will poke through.
- **FBX only:** FBX can't carry the combined "ORM" texture. In your engine, connect `T_Pip_ORM` yourself:
  red = ambient occlusion, green = roughness, blue = metallic. Import it as *linear* (not sRGB).
- **Unreal and FBX:** the normal map is OpenGL style, so tick *Flip Green Channel* on `T_Pip_N`.

## How Pip is made

Each script does one step and hands its result to the next.

| Step | Script | What happens |
|---|---|---|
| 1 | `stage1_character.py` | A rough shape, to get the silhouette right |
| 2 | `stage2_sculpt.py` | A super-detailed version: 3.4 million triangles of stitches, folds and wicker |
| 3 | `stage3_retopo.py` | A clean, light version a game can run, with edge loops where joints bend |
| 4 | `stage4_uv.py` | Cuts and flattens the surface like a sewing pattern, so images can wrap onto it |
| 5 | `stage5_texture.py` | "Bakes" the detail of step 2 into images for step 3. This is why a light model looks detailed |
| 6 | `stage6_rig.py` | Adds the skeleton, and decides which bones move which skin |
| 7 | `stage7_animate.py` | Poses the skeleton over time |
| 8 | `stage8_export.py` | Writes the files, then loads them again and compares every point |

`pip_common.py` has the colours and shared tools, `pip_shape.py` the body, and `pip_parts.py` the hat, scarf, basket and face.

### Try changing something

You need Python 3.13. Install Blender as a Python package:

```bash
pip install bpy==5.3.1
```

Build everything (roughly 6 minutes on 4 cores, and about 9 GB of free memory):

```bash
python source/build_pip.py
```

Good first experiments:

- **Bigger wave:** change `RAISE` in `stage7_animate.py`, then run `python source/build_pip.py 7 8` (a few seconds).
- **Red hat:** change `hat` and `hat_light` in `pip_common.py`, then run `python source/build_pip.py 2 3 4 5 6 7 8`.

The scripts stop with an error if something breaks: skin tearing, feet through the floor, the hand hitting the hat,
or an export that doesn't match.

## Limits

- The face has blinking and eyebrow bones, but no jaw: the smile is part of the sculpt.
- Hands are mittens with a thumb, so no separate fingers.
- There is one level of detail (no lighter versions for far away).
