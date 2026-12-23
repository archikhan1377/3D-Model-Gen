"""Downloads the free ingredients into build/data: human bodies, clothes and recorded fight moves (about 310 MB).
python3 get_data.py"""
import io
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FIGHT_DATA", os.path.join(HERE, "..", "build", "data"))
MPFB = "https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip"
MAKEHUMAN = "http://old-releases.ubuntu.com/ubuntu/pool/universe/m/makehuman/makehuman-data_1.1.1-1.2_all.deb"
MOCAP = "https://huggingface.co/datasets/codepawl/cmu-mocap-glb/resolve/main/skeleton/"
CLIPS = ["14_02-boxing", "144_20-punch-sequence", "144_07-left-blocks", "135_11-yokogeri", "135_07-mawashigeri", "13_17-boxing", "09_01-run",
         "75_16-jump-kick", "90_18-rugpullfall", "140_08-get-up-from-ground-laying-on-back", "90_13-bck-flp-twst-fall"]


def get(url):
    print("downloading", url.rsplit("/", 1)[-1], flush=True)
    for wait in (5, 15, 30, 60, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code not in (429, 502, 503) or not wait:
                raise
            print(f"  the server is busy, trying again in {wait} seconds", flush=True)
            time.sleep(wait)


def unpack_deb(raw, out):
    """A .deb is a small archive with a big archive inside."""
    at = 8
    while at < len(raw):
        name, size = raw[at:at + 16].decode().strip(), int(raw[at + 48:at + 58])
        if name.startswith("data.tar"):
            with tarfile.open(fileobj=io.BytesIO(raw[at + 60:at + 60 + size])) as t:
                for m in t.getmembers():
                    part = m.name.split("usr/share/makehuman/", 1)
                    if len(part) == 2 and part[1] and m.isfile():
                        m.name = part[1]
                        t.extract(m, out, filter="data")
        at += 60 + size + size % 2


def main():
    os.makedirs(os.path.join(DATA, "mocap"), exist_ok=True)
    if not os.path.exists(os.path.join(DATA, "mpfb")):
        with zipfile.ZipFile(io.BytesIO(get(MPFB))) as z:
            z.extractall(os.path.join(DATA, "mpfb.part"))
        inside = os.listdir(os.path.join(DATA, "mpfb.part"))
        root = os.path.join(DATA, "mpfb.part") if "data" in inside else os.path.join(DATA, "mpfb.part", inside[0])
        shutil.move(root, os.path.join(DATA, "mpfb"))
    if not os.path.exists(os.path.join(DATA, "makehuman")):
        unpack_deb(get(MAKEHUMAN), os.path.join(DATA, "makehuman"))
    for c in CLIPS:
        p = os.path.join(DATA, "mocap", c.split("-")[0] + ".glb")
        if not os.path.exists(p):
            raw = get(f"{MOCAP}{c}/{c}_skeleton.glb")
            if raw[:4] != b"glTF":
                raise SystemExit("the server sent something else (busy?), try again in a minute: " + raw[:120].decode(errors="replace"))
            open(p, "wb").write(raw)
    print("all ingredients are in", os.path.abspath(DATA))


if __name__ == "__main__":
    main()
