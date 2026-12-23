"""Builds one fighter and saves build/<name>.blend.   python build_fighter.py volt | cinder"""
import importlib
import os
import sys
import bpy
from bl import clear
from body_kit import BUILD, Fighter

who = sys.argv[1]
clear()
F = Fighter(who)
importlib.import_module(who).build(F)
bpy.ops.file.pack_all()
path = os.path.abspath(os.path.join(BUILD, f"{who}.blend"))
bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)
print("saved", path, sum(len(o.data.polygons) for o in F.objects), "faces", len(F.sk), "bones")

import json                                                      # the motion code needs the skeleton, but not Blender
rest = {b.name: [list(b.head_local), list(b.tail_local), b.parent.name if b.parent else None,
                 list(b.matrix_local.to_quaternion())] for b in F.rig.data.bones}
json.dump(dict(bones=rest, back={k: list(v) for k, v in F.back.items()}), open(os.path.join(BUILD, f"{who}_rig.json"), "w"))
