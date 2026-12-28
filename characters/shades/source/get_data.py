"""Downloads the starting mesh: the public-domain (CC0) human from the MakeHuman community, 46 MB."""
import io, os, shutil, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.environ.get("SHADES_BUILD", os.path.join(HERE, "..", "build")), "mpfb")
URL = "https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip"


def main():
    if os.path.exists(os.path.join(OUT, "data", "3dobjs", "base.obj")):
        return
    print("[0] downloading the starting mesh", flush=True)
    raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})).read()
    part = OUT + ".part"
    shutil.rmtree(part, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(part, [n for n in z.namelist() if "data/3dobjs/base.obj" in n or "data/targets/" in n])
    os.rename(part, OUT)


if __name__ == "__main__":
    main()
