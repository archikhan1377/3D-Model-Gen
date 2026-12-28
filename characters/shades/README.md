# Shades

![Four views of the bust next to its bare clay sculpt](preview.jpg)

A comic-style bust made from two drawings: one front view, one side view.
Head, hair, sunglasses and shirt are all built by the scripts in `source/`.

## Which file do I need?

| File | Use it for |
|---|---|
| `Shades.blend` | Opening and changing him in Blender 5.3 or newer. Keep it next to `textures/`. |
| `Shades.glb` | Godot, Unity (with the glTFast package), web pages. One file with everything inside. |
| `textures/` | The painted images: skin, eyes, hair, lenses, shirt. |
| `viewer.html` | A 3D viewer. Run `python -m http.server` in this folder, then open `localhost:8000/viewer.html`. |

## Look around in Blender

1. Open `Shades.blend` and press **0** on the number pad to look through the camera.
2. Hold **Z** and pick *Rendered* to see the final look.
3. Things are sorted into groups, top right. Click the eye next to one to hide it:

| Group | What's in it |
|---|---|
| `COL_Head` | Skin, eyes, brows, hair |
| `COL_Glasses` | The sunglasses. There are real eyes behind them |
| `COL_Shirt` | Shirt, collar, buttons, T-shirt |
| `COL_Ink` | The black outlines |
| `COL_Cameras` | `CAM_Front` and `CAM_Side` line up exactly with the two drawings |

## How it works

| Step | Script | What happens |
|---|---|---|
| 0 | `get_data.py` | Downloads a free, plain human head to start from |
| 1 | `stage1_fit.py` | **The likeness.** Bends that head until it lines up with both drawings |
| 2 | `stage2_sculpt.py` | Adds nostrils, cheekbones, ear folds and neck muscles, then unwraps the skin flat |
| 3 | `stage3_paint.py` | Paints the skin, including about 8,000 single beard and brow hairs |
| 4 | `stage4_hair.py` | Grows the hair: about 200 fill-in locks, plus 51 placed by hand |
| 5 | `stage5_wear.py` | Makes the sunglasses and the peach shirt |
| 6 | `stage6_finish.py` | Adds ink outlines, lights and cameras |
| 7 | `stage7_export.py` | Writes the files, then opens them again to check them |

### Three ideas worth stealing

- **Two drawings make one 3D shape.** The front drawing says how far left and how high a point is. The side
  drawing says how far back and how high. Put together, that's a place in 3D. Do it for about 100 points on the
  face, let everything between them stretch like rubber, and the likeness appears.
- **Ink outlines are a trick.** They're a slightly bigger copy of the model, painted black and turned inside out.
  You only ever see it peeking out around the edge.
- **Hair is big shapes, not strands.** Each lock is one leaf-shaped piece. The outline sells it, not the count.

## Try changing something

You need Python 3.13:

```bash
pip install bpy==5.3.1 numpy scipy opencv-python-headless pillow
```

Build everything (about 3 minutes on 4 cores):

```bash
python source/build_shades.py
```

Good first experiments (each takes under half a minute):

- **Silver glasses:** in `stage5_wear.py`, change `#D9AE62` next to `MAT_Gold` to `#C8CCD2`, then run
  `python source/build_shades.py 5 6 7`.
- **Blue shirt:** in `stage5_wear.py`, change `#393944` and `#434350`, then run the same command.
- **Brown hair:** in `stage4_hair.py`, change `#1C1615` and `#352A28` inside `hair_texture`, then run
  `python source/build_shades.py 4 5 6 7`.

## Facts

| | |
|---|---|
| Size | Life size: chin to top of hair is about 25 cm |
| Triangles | About 290,000, plus 90,000 for the ink outlines |
| Skin texture | 4096 x 4096 |
| Origin | On the floor, under the middle of the bust |

## Limits

- It's a still bust: no skeleton, and the mouth and eyes don't move.
- It's a detailed display model. For a game character it would need a lighter version.
- The back of the head, the right side and the eyes are my guess, because the drawings don't show them.
- The drawings disagree in places (the ears are bigger in the side view), so the model sits in between.

The starting head comes from [MakeHuman](http://www.makehumancommunity.org/) and is public domain (CC0).
