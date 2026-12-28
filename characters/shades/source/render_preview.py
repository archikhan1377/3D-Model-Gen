"""Renders preview.jpg: three-quarter, front, side and back view, plus the bare clay sculpt."""
from common import *


def run(size=(720, 926), samples=32):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "Shades.blend"))
    cam = lambda n: bpy.data.objects["CAM_" + n]
    pics = [shoot(os.path.join(BUILD, f"p_{n}.png"), cam(n), size, samples) for n in ("Hero", "Front", "Side", "Back")]
    for o in bpy.data.objects:
        o.hide_render = o.hide_render or o.name.startswith(("INK_", "SM_Glasses"))
    bpy.context.view_layer.material_override = material("MAT_Clay", "#D3AD95", .6)
    pics.append(shoot(os.path.join(BUILD, "p_Clay.png"), cam("Hero"), size, samples))
    sheet(pics, os.path.join(BUILD, "preview.png"), 5)
    from PIL import Image
    Image.open(os.path.join(BUILD, "preview.png")).save(os.path.join(OUT, "preview.jpg"), quality=90)


if __name__ == "__main__":
    run()
