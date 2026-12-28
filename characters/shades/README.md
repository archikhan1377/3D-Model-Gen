# Shades

![Four views of the bust next to its bare clay sculpt](preview.jpg)

A comic-style bust made from two drawings: one front view, one side view. He talks, blinks, winks
and peeks over his sunglasses. Everything is built by the scripts in `source/`.

**Watch him** (with sound): ["Ami Bangali!"](shades_bangali.mp4) and ["You like the shirt?"](shades_talk.mp4)

## Which file do I need?

| File | Use it for |
|---|---|
| `Shades.blend` | Opening and changing him in Blender 5.3 or newer. Keep it next to `textures/`. |
| `Shades.glb` | Godot, Unity (with the glTFast package), web pages. Face shapes, bones and all five clips are inside. |
| `voice_bangali.mp3`, `voice.mp3` | His lines, to play together with the Bangali and Talk clips. |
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
| `COL_Rig` | `RIG_Shades`, the skeleton that moves him |
| `COL_Cameras` | `CAM_Front` and `CAM_Side` line up exactly with the two drawings |

## Make him move

**Watch everything.** Press **space**. All five clips are on the timeline one after another, with his voice in
the right places. The names under the timeline show where each one starts.

| Clip | What happens |
|---|---|
| `AN_Shades_Bangali` | 4 s. "আমি বাঙালি!" (*Ami Bangali*, "I'm Bengali!") |
| `AN_Shades_Idle` | 10 s, loops. Breathes, looks around, blinks |
| `AN_Shades_Talk` | 7 s. "Hey! You like the shirt? Yeah. It's pretty peachy." |
| `AN_Shades_Peek` | 6 s. The sunglasses slide down, he looks at you and winks |
| `AN_Shades_Wow` | 4 s. Surprise, then a laugh |

**Pose the face yourself.** First switch the show off: open the *Nonlinear Animation* editor and untick
*Show A* and *Show B*. Then click his skeleton (`RIG_Shades`), open the orange *Object* tab on the right and find
*Custom Properties*. Those are 16 sliders: `jaw`, `smile_L`, `brow_up_R`, `blink_L` and so on. Drag them.
To keep a pose, hover over a slider and press **I**. That saves a key at the current moment.

**Turn the head.** Press **Ctrl+Tab** for Pose Mode, click the `head` bone, press **R** and move the mouse.
Move the `look` bone and both eyes follow it.

**Change a clip.** In the *Nonlinear Animation* editor, click its strip and press **Tab** to edit it, then **Tab** again when you're done.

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
| 7 | `stage7_rig.py` | Adds the face sliders, bones, teeth and a tongue |
| 8 | `stage8_perform.py` | **The acting.** When he nods, blinks and smiles, and which mouth shape goes with which sound |
| 9 | `stage9_export.py` | Writes the files, then opens them again to check them |

`make_voice.py` records his lines and `render_film.py` renders the videos. You only need them to change those.

### Five ideas worth stealing

- **A face slider is a list of small trips.** "Smile" just says how far each point of the skin travels. At 0.5,
  every point goes half way. Add two lists together and you get a smile *with* a raised eyebrow.
- **Lip-sync is about ten mouth shapes.** The voice program knows when each sound starts, so "oo" gets round lips
  and "p" gets closed ones. The lips move a tiny bit before the sound, just like yours do.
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

- **Bigger wink:** in `stage8_perform.py`, find `# the wink` and change `hold=.22` to `hold=.8`, then run
  `python source/build_shades.py 8 9`.
- **Silver glasses:** in `stage5_wear.py`, change `#D9AE62` next to `MAT_Gold` to `#C8CCD2`, then run
  `python source/build_shades.py 5 6 7 8 9`.
- **Blue shirt:** in `stage5_wear.py`, change `#393944` and `#434350`, then run the same command.
- **Brown hair:** in `stage4_hair.py`, change `#1C1615` and `#352A28` inside `hair_texture`, then run
  `python source/build_shades.py 4 5 6 7 8 9`.

## Facts

| | |
|---|---|
| Size | Life size: chin to top of hair is about 25 cm |
| Triangles | About 305,000, plus 90,000 for the ink outlines |
| Bones | 7: `root`, `neck`, `head`, `L_eye`, `R_eye`, `glasses`, `look` |
| Face sliders | 16 (shape keys, or "morph targets" in game engines) |
| Skin texture | 4096 x 4096 |
| Origin | On the floor, under the middle of the bust |

## Limits

- He knows two lines. For a new one, change `LINES` in `make_voice.py`, run it, then rebuild with `8 9`.
  Sounds he hasn't used yet may need a mouth shape in the `MOUTH` list, and the nods are timed to this line.
- The sunglasses hide his eyes, so blinks only show from the side or during the peek.
- It's a detailed display model. For a game character it would need a lighter version.
- The back of the head, the right side and the eyes are my guess, because the drawings don't show them.
- The drawings disagree in places (the ears are bigger in the side view), so the model sits in between.

## Credits

- Starting head and basic face movements: [MakeHuman](http://www.makehumancommunity.org/), public domain (CC0)
- Voices: both are computer voices made with [Piper](https://github.com/OHF-Voice/piper1-gpl), not recordings of anyone saying these lines
  - English: "Bryce", public domain
  - Bengali: speaker 00779 from Google's [Bengali speech recordings](https://www.openslr.org/37/), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
    If you share something with this voice, credit it like this
