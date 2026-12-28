"""Optional: records his lines again, e.g. after you change LINES. Needs: pip install piper-tts onnx
Writes voice/<name>.wav and voice/<name>.json (when each speech sound starts and stops).

Everything runs on your own computer. "Bryce" is public domain. The Bengali voice is speaker 00779 of
Google's Bengali recordings (openslr.org/37, CC BY-SA 4.0). Both are made for Piper."""
import json, os, subprocess, sys, urllib.request, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.environ.get("SHADES_BUILD", os.path.join(HERE, "..", "build"))
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
BRYCE, BENGALI = "en/en_US/bryce/medium/en_US-bryce-medium.onnx", "bn/bn_BD/google/medium/bn_BD-google-medium.onnx"
# Every recording comes out a little different. If a word sounds mumbled, run it again or make it slower.
# name: (voice, speaker number, what it means, silence before it, [(text, silence after it in seconds, speed: bigger = slower)])
LINES = {
    "line": (BRYCE, None, "Hey! You like the shirt? Yeah. It's pretty peachy.", .35,
             [("Hey!", .55, 1.0), ("You like the shirt?", .95, 1.02), ("Yeah.", .45, 1.12), ("It's pretty [[ pˈiːtʃi ]].", .5, 1.08)]),
    # [[ ]] holds a word in phonetic spelling: without it the voice says "peaky"
    "bangali": (BENGALI, 4, "আমি বাঙালি! (Ami Bangali: I'm Bengali!)", .45, [("আমি বাঙালি!", 1.7, 1.35)]),
}


def record(name):
    from piper_tts import PiperVoice, SynthesisConfig
    where, speaker, meaning, lead, parts = LINES[name]
    model = os.path.join(BUILD, os.path.basename(where).split("-")[1] + ".onnx")
    if not os.path.exists(model):
        for a, b in ((PIPER + where, model), (PIPER + where + ".json", model + ".json")):
            urllib.request.urlretrieve(a, b)
        subprocess.run([sys.executable, "-W", "ignore", "-m", "piper_tts.patch_voice_with_alignment", model], check=True, capture_output=True)
    v = PiperVoice.load(model)
    sr = v.config.sample_rate
    sound, marks = [np.zeros(int(lead * sr))], []
    for text, gap, speed in parts:
        t = sum(map(len, sound)) / sr
        for c in v.synthesize(text, SynthesisConfig(speaker_id=speaker, length_scale=speed, noise_scale=.45, noise_w_scale=.35), include_alignments=True):
            assert c.phoneme_alignments, "this voice has no timing information"
            for p in c.phoneme_alignments:
                d = p.num_samples / sr
                marks.append((p.phoneme, round(t, 4), round(t + d, 4)))
                t += d
            sound.append(c.audio_float_array)
            t = sum(map(len, sound)) / sr
        sound.append(np.zeros(int(gap * sr)))
    a = np.concatenate(sound)
    a = a / np.abs(a).max() * .89
    with wave.open(os.path.join(HERE, "voice", name + ".wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype(np.int16).tobytes())
    json.dump(dict(text=meaning, length=round(len(a) / sr, 3), sounds=marks), open(os.path.join(HERE, "voice", name + ".json"), "w"), ensure_ascii=False)
    print(f"[voice] {name}: {len(a) / sr:.1f} s, {len(marks)} sounds")


if __name__ == "__main__":
    for n in sys.argv[1:] or LINES:
        record(n)
