# Volt vs Cinder: a 20-second 3D fighting-game animation

![Six moments from the fight](preview.png)

A street brawler with lightning in his hands meets a masked knight full of embers, on a neon rooftop at dusk.
Volt is a 3D sculpt of the character in the reference picture. Cinder, the rooftop, the effects and the sound are original.

Everything was made with Blender, driven by the Python scripts in `source/`. No downloaded models, no motion capture,
no recorded sounds.

## Which file do I need?

| File | Use it for |
|---|---|
| `fight.mp4` | Watching it. 1920 x 1080, 24 frames per second, with sound. |
| `fight.blend` | Opening the scene in Blender 5.3 or newer. Press the space bar to play it. |
| `preview.png` | A quick look. |

**Tip for the .blend:** it is a heavy scene. In the viewport use *Solid* shading to play it, and switch to *Rendered*
only when you stop on a frame. Numpad 0 looks through the film camera. The health bars, titles, glow and sound are added
after rendering, so you won't find those in Blender.

## What happens, second by second

| Time | Beat |
|---|---|
| 0 - 2.3 | Volt powers up and drops into the stance from the reference picture |
| 2.3 - 3.9 | Cinder slams his gauntlets together and catches fire |
| 3.9 - 8.3 | "Round 1, fight!" A jab, a blocked cross, a dodged hook, a body blow, a spinning kick |
| 8.3 - 10.4 | Cinder charges through and Volt skids across the roof |
| 10.4 - 12.7 | Cinder leaps and smashes the floor. Volt backflips clear |
| 12.7 - 15.2 | Six-hit combo that ends in an uppercut |
| 15.2 - 18.1 | Super move: Thunder Palm. K.O. |
| 18.1 - 20 | Volt wins |

## Facts

| | |
|---|---|
| Length | 480 frames, 20.0 seconds |
| Volt | 1.84 m tall, 65 bones, 496,000 points |
| Cinder | 2.03 m tall, 63 bones, 391,000 points |
| Renderer | Cycles, 1280 x 720, 10 samples per pixel plus denoising, enlarged to 1080p |
| Render time | About an hour and a half on 4 processor cores, no graphics card |

These are *film* models. A real game would want about 50 times fewer points, so treat them as the detailed
version you'd make first and simplify later.

## How it is made

| Step | Script | What happens |
|---|---|---|
| 1 | `parts.py` | Sculpts both fighters out of maths: "a ball here, melted into a tube there". `hero_*.py` and `rival.py` hold the shapes |
| 2 | `choreo.py` | The fight itself: a list of poses with times. It also checks that every blow lands and no foot goes through the floor |
| 3 | `cameras.py`, `stage.py`, `fx.py` | Camera angles, the rooftop, and the lightning, fire, sparks and dust |
| 4 | `film.py` | Puts it all in one Blender scene |
| 5 | `render.py` | Turns the scene into 480 pictures. You can stop and restart it |
| 6 | `audio.py` | Builds music, punches and thunder from sine waves and noise |
| 7 | `post.py` | Adds glow, health bars, titles and sound, and writes the video |

`skincheck.py` bends both fighters through the whole fight and reports skin that stretches like chewing gum. It exists
because the first version had exactly that: Volt's chin was attached mostly to his neck instead of his skull, and the skin there
stretched up to 64 times its length when he looked up.

`skeleton.py` works out elbows and knees from where the hands and feet should be. That is called *inverse kinematics*,
and it's why a punch only needs "put the fist on his chin".

### Three tricks that make a hit feel strong

1. **Hit-stop.** On impact both fighters freeze for about a tenth of a second. Your eye reads the pause as weight.
2. **Anticipation.** Before every punch the hips turn the *other* way first. Without it, moves look weightless.
3. **Lie with the camera.** The shake, the flash and the zoom last only a few frames each. You feel them more than you see them.

## Try changing something

You need Python 3.13, plus `ffmpeg` for the video (and `espeak-ng` if you want the announcer).

```bash
pip install bpy==5.3.1 scipy scikit-image pillow opencv-python-headless
```

Then build everything from scratch:

```bash
bash source/build_all.sh
```

Good first experiments, easiest first:

- **New names.** Change `HERO`, `RIVAL` and `SUPER` at the top of `post.py`. No rendering needed: just run `post.py` again.
- **Purple lightning.** Change `TEAL` near the top of `fx.py`.
- **Heavier hits.** In `choreo.py`, each line of `HITS` is (time, who gets hit, damage, freeze, power). Try doubling a freeze.
- **A new pose.** `poses.py` has the guard stance. Move `lh` (left hand: forward, left, up, in metres) and see what the arm does.
- **See your change fast.** `python sticks.py out.png 12.7 15.2 0.1` draws the fight as stick figures in seconds, with the real cameras.
