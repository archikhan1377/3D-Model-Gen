"""Optional: records his line again, e.g. after you change LINE. Needs: pip install piper-tts onnx
Writes voice/line.wav and voice/line.json (when each speech sound starts and stops).

The voice is "Bryce" for Piper, public domain. Everything runs on your own computer."""
import json, os, subprocess, sys, urllib.request, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.environ.get("SHADES_BUILD", os.path.join(HERE, "..", "build"))
URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/bryce/medium/en_US-bryce-medium.onnx"
# text, silence after it in seconds, speed (bigger = slower)
LINE = [("Hey!", .55, 1.0), ("You like the shirt?", .95, 1.02), ("Yeah.", .45, 1.12), ("It's pretty [[ pˈiːtʃi ]].", .5, 1.08)]
# [[ ]] holds a word in phonetic spelling: without it the voice says "peaky" 


def main():
    from piper_tts import PiperVoice, SynthesisConfig
    model = os.path.join(BUILD, "bryce.onnx")
    if not os.path.exists(model):
        for a, b in ((URL, model), (URL + ".json", model + ".json")):
            urllib.request.urlretrieve(a, b)
        subprocess.run([sys.executable, "-W", "ignore", "-m", "piper_tts.patch_voice_with_alignment", model], check=True, capture_output=True)
    v = PiperVoice.load(model)
    sound, marks, t = [np.zeros(int(.35 * 22050))], [], .35
    for text, gap, speed in LINE:
        for c in v.synthesize(text, SynthesisConfig(length_scale=speed, noise_scale=.55, noise_w_scale=.6), include_alignments=True):
            sr = c.sample_rate
            assert c.phoneme_alignments, "this voice has no timing information"
            for p in c.phoneme_alignments:
                d = p.num_samples / sr
                marks.append((p.phoneme, round(t, 4), round(t + d, 4)))
                t += d
            sound.append(c.audio_float_array)
            t = sum(map(len, sound)) / sr
        sound.append(np.zeros(int(gap * sr)))
        t = sum(map(len, sound)) / sr
    a = np.concatenate(sound)
    a = a / np.abs(a).max() * .89
    with wave.open(os.path.join(HERE, "voice", "line.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype(np.int16).tobytes())
    json.dump(dict(text=" ".join(x[0] for x in LINE).replace("[[ pˈiːtʃi ]]", "peachy"), length=round(len(a) / sr, 3), sounds=marks), open(os.path.join(HERE, "voice", "line.json"), "w"), ensure_ascii=False)
    print(f"[voice] {len(a) / sr:.1f} s, {len(marks)} sounds")


if __name__ == "__main__":
    main()
