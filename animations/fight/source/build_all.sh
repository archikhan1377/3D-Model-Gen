#!/usr/bin/env bash
# Everything from nothing to the finished film. Run it again after a change: only delete what must be redone.
set -e
cd "$(dirname "$0")"
python parts.py hero                         # sculpt Volt
python parts.py rival                        # sculpt Cinder
python choreo.py                             # work out the motion and check it
python skincheck.py                          # look for skin or cloth that stretches too far
python film.py ../build/fight.blend             # put the Blender scene together
python render.py ../build/fight.blend ../build/frames
python audio.py ../build/sound.wav
python post.py ../build/frames ../build/sound.wav ../build/fight.mp4
