# VOLT vs CINDER

![Four moments from the film](preview.jpg)

A 27-second fighting-game match, made in Blender. **VOLT** is the fighter from the reference picture
(teal flannel, taped fists, lightning). **CINDER** is an original rival made for him to fight.

## Which file do I need?

| File | What it is |
|---|---|
| `VOLT_vs_CINDER.mp4` | The finished film: 1920 x 1080, 30 frames per second, with sound |
| `Fight.blend` | The whole 3D scene. Open it in Blender 5.3 or newer and press the space bar |
| `source/` | The Python scripts that make everything |

The health bars, glow, flames and sound are added after Blender, so you won't see them inside `Fight.blend`.

## Look around in Blender

1. Open `Fight.blend` and press **0** on the number pad to look through the film camera.
2. Press **space** to play. If it's slow, switch to *Solid* view (the plain circle, top right).
3. Drag the blue playhead at the bottom to jump around. Good stops:

| Frame | Moment |
|---|---|
| 61 | VOLT's pose from the reference picture |
| 299 | First punch of the combo |
| 404 | The uppercut |
| 517 | Lightning power-up |
| 630 | The flying super kick |

Blender counts from 1, the scripts count from 0. That's why numbers in the scripts are one lower.

## How it works

A film is just a pile of pictures shown quickly: here, 818 of them. The computer needs to know where
everything is in each one, and then it calculates how light bounces around to paint the picture.

| Step | Script | What happens |
|---|---|---|
| 1 | `get_data.py` | Downloads the free ingredients: human body shapes and recorded fight moves |
| 2 | `build_fighter.py` | Shapes both bodies, makes clothes and hair, and puts a skeleton inside (`volt.py`, `cinder.py`) |
| 3 | `fight.py` | **The choreography.** Places the moves on a timeline and makes fists land where they should |
| 4 | `scene.py` | Puts fighters, rooftop (`arena.py`), lightning (`effects.py`) and camera (`camera.py`) together |
| 5 | `masks.py` | Draws each fighter's outline, so flames can appear *behind* them |
| 6 | `render.py` | Blender paints all 818 pictures. This is the slow part |
| 7 | `sound.py` | Makes the music and punches from maths |
| 8 | `post.py` | Adds flames, glow and health bars, then glues pictures and sound into a film |

### Tricks real fighting games use, that you can spot here

- **Hit-stop:** when a punch lands, everything freezes for a split second. It makes the hit feel heavy.
- **Slow motion** on the uppercut and the super kick, so you have time to enjoy them.
- **Screen shake and flashes:** the camera "feels" the impact too.
- **Motion capture:** the moves are recordings of real people, then bent so the two fighters actually meet.

## Try changing something

You need Python 3.13, [ffmpeg](https://ffmpeg.org/), and Blender as a Python package:

```bash
pip install bpy==5.3.1 numpy scipy pillow opencv-python-headless
```

Make a small, rough version of the whole film first (about 15 minutes, plus 310 MB of downloads):

```bash
python source/build_fight.py --quick
```

Good first experiments:

| Change this | In this file | Then run |
|---|---|---|
| The names on screen: look for `"VOLT"` and `"THE STORM IN THE STREET"` | `source/post.py` | `python source/build_fight.py --quick 8` |
| How long hits freeze: the numbers in `FREEZE` | `source/fight.py` | `python source/build_fight.py --quick 3 4 5 6 7 8` |
| How much health a hit costs: the numbers in `HURT` | `source/post.py` | `python source/build_fight.py --quick 8` |

Finished pictures are kept and skipped next time. After changing the fight itself, delete `build/frames_quick` first.

The full-quality version is the same command without `--quick`. It draws every picture at the full
1920 x 1080 size and takes about two and a half hours on 4 processor cores. If you stop it, run it again and it
carries on from the last finished picture.

## Credits

| What | From | Licence |
|---|---|---|
| Body shapes, skin, base clothes | [MakeHuman](http://www.makehumancommunity.org/) and MPFB | CC0 (free for anything) |
| Recorded moves | [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/) | Free to use; don't resell the raw recordings |
| Announcer | "Bryce" voice for [Piper](https://github.com/rhasspy/piper) | Public domain |
| Lettering | Big Shoulders | SIL Open Font License |
| Everything else | The scripts in `source/` | |

The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.
