#!/usr/bin/env python3
"""Compares what llama.blood makes of sound with llama.cpp, exactly.

    sound_suite.py samples --tool vision_tool --ref ref_sound [--count 300] [--seed 1] [--files FOLDER]
    sound_suite.py encode --tool vision_tool --ref ref_vision -m model.gguf --mmproj mmproj.gguf [--count 4]
    sound_suite.py golden --ref-sound ref_sound --ref ref_vision -m models/arch/llama-bias.gguf --mmproj models/arch/hearing.gguf \\
        --out parity/fixtures/golden/ref_sound.json

`samples` makes WAV, FLAC and MP3 files of every kind, and damaged copies of them, and compares the samples that
both read. FLAC and MP3 files need ffmpeg, or a folder of files made elsewhere.
`encode` compares the tokens around a sound in a prompt and the vectors that an audio model turns it into.
`golden` writes what llama.cpp makes of small sounds with the tiny models of make_models.py, for the unit tests.
The references are built from ref_sound.cpp and ref_vision.cpp.
"""
import argparse
import base64
import hashlib
import json
import math
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile


def tone(rng, frames, channels, rate):
    """Notes and noise, as numbers from -1 to 1."""
    notes = [(rng.uniform(50, rate * 0.6), rng.uniform(0, 0.4)) for _ in range(rng.randrange(1, 4))]
    noise = rng.choice([0, 0.01, 0.3])
    out = []
    for i in range(frames):
        for c in range(channels):
            v = sum(a * math.sin(f * (1 + c / 9) * i * 6.283185307 / rate) for f, a in notes) + noise * rng.uniform(-1, 1)
            out.append(max(-1.0, min(1.0, v)))
    return out


def riff(chunks):
    body = b"WAVE" + b"".join(k + struct.pack("<I", len(d)) + d + b"\0" * (len(d) % 2) for k, d in chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


RATES = [16000, 16000, 8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000, 6000, 15999]


def wav(rng):
    kind = rng.choice(["int8", "int16", "int16", "int24", "int32", "int64", "f32", "f64", "alaw", "mulaw", "ms", "ima"])
    channels = rng.choice([1, 1, 2, 2, 3, 6, rng.randint(7, 254)]) if kind not in ("ms", "ima") else rng.choice([1, 2])
    rate = rng.choice(RATES)
    frames = rng.choice([1, 2, 7, 160, 1023, 1025, 3000])
    n = frames * channels
    extra = b""
    fact = []
    if kind.startswith("int"):
        width = int(kind[3:]) // 8
        tag, bits, block = 1, width * 8, width * channels
        top = 1 << (width * 8 - 1)
        values = [max(-top, min(top - 1, round(v * top))) for v in tone(rng, frames, channels, rate)]
        data = b"".join((v + 128 if width == 1 else v).to_bytes(width, "little", signed=width > 1) for v in values)
    elif kind in ("f32", "f64"):
        tag, bits = 3, int(kind[1:])
        block = bits // 8 * channels
        data = struct.pack(f"<{n}{'f' if bits == 32 else 'd'}", *tone(rng, frames, channels, rate))
    elif kind in ("alaw", "mulaw"):
        tag, bits, block, data = 6 if kind == "alaw" else 7, 8, channels, rng.randbytes(n)
    else:
        block, bits = rng.choice([256, 512, 1024]), 4
        data = b""
        for _ in range(rng.randrange(1, 4)):
            if kind == "ms":
                head = bytes(rng.randrange(7) for _ in range(channels)) + b"".join(struct.pack("<h", rng.randrange(16, 900)) for _ in range(channels))
                head += rng.randbytes(4 * channels)
            else:
                head = b"".join(struct.pack("<hBB", rng.randrange(-9000, 9000), rng.randrange(89), 0) for _ in range(channels))
            data += head + rng.randbytes(block - len(head))
        data = data[: len(data) - rng.choice([0, 0, 0, 40])]
        tag = 2 if kind == "ms" else 17
        extra = struct.pack("<HH", 2, 500)
        if rng.random() < 0.3:
            fact = [(b"fact", struct.pack("<I", rng.randrange(1, 2000)))]
    form = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    if tag in (1, 3) and rng.random() < 0.3:
        guid = struct.pack("<H", tag) + bytes.fromhex("000000001000800000aa00389b71")
        form = struct.pack("<H", 0xFFFE) + form[2:] + struct.pack("<HHI", 22, bits, 0) + guid
    chunks = [(b"fmt ", form + extra)] + fact
    if rng.random() < 0.3:
        chunks.insert(rng.randrange(len(chunks) + 1), (b"LIST", rng.randbytes(rng.randrange(20))))
    return f"wav {kind} {channels}ch {rate} Hz {frames}", riff(chunks + [(b"data", data)])


def packed(rng, folder):
    """A FLAC or MP3 file from ffmpeg."""
    channels, frames = rng.choice([1, 2, 2]), rng.choice([100, 1500, 5000, 20000])
    kind = rng.choice(["flac", "flac", "mp3", "mp3", "mp2"])
    rate = rng.choice([8000, 16000, 16000, 44100, 48000, 96000] if kind == "flac" else [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000])
    if kind == "mp2":
        rate = rng.choice([16000, 22050, 24000, 32000, 44100, 48000])
    if kind == "flac":
        channels = rng.choice([1, 2, 2, 5, 8])
    values = tone(rng, frames, channels, rate)
    raw = struct.pack(f"<{len(values)}f", *values)
    options = []
    if kind == "flac":
        options = ["-sample_fmt", rng.choice(["s16", "s32"]), "-compression_level", str(rng.randrange(13))]
    elif kind == "mp3":
        options = rng.choice([["-q:a", str(rng.randrange(10))], ["-b:a", rng.choice(["32k", "64k", "128k"])], ["-abr", "1", "-b:a", "64k"]])
        options = options + ["-joint_stereo", str(rng.randrange(2)), "-write_xing", str(rng.randrange(2))]
        if rng.random() < 0.3:
            options += ["-id3v2_version", "0", "-write_id3v1", "1"]
    else:
        options = ["-b:a", rng.choice(["32k", "64k", "96k", "160k"]) if channels == 1 or rate < 32000 else rng.choice(["64k", "128k", "192k", "384k"])]
    out = folder / f"made.{kind}"
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "-", *options, str(out)],
                          input=raw, capture_output=True)
    if made.returncode:
        return None
    return f"{kind} {channels}ch {rate} Hz {frames} {' '.join(options)}", out.read_bytes()


def damage(rng, data):
    data = bytearray(data)
    if rng.random() < 0.3:
        return bytes(data[: rng.randrange(len(data))])
    if rng.random() < 0.2:
        at = rng.randrange(len(data))
        del data[at : at + rng.randrange(1, 400)]
        return bytes(data)
    for _ in range(rng.choice([1, 1, 2, 5, 20])):
        data[rng.randrange(min(len(data), rng.choice([60, 1 << 30])))] = rng.choice([0, 0xFF, rng.randrange(256)])
    return bytes(data)


def make_sounds(rng, count, folder, files):
    whole = [wav(rng) for _ in range(count)]
    if files:
        whole += [(p.name, p.read_bytes()) for p in sorted(pathlib.Path(files).iterdir())]
    if shutil.which("ffmpeg"):
        whole += [made for made in (packed(rng, folder) for _ in range(count)) if made]
    yield from whole
    for name, data in whole * (1 if len(whole) > 100 else 5):
        yield f"damaged {name}", damage(rng, data)


def split_sounds(data):
    at, out = 0, []
    while at < len(data):
        size = struct.unpack_from("<I", data, at)[0] * 4
        out.append(data[at + 4 : at + 4 + size])
        at += 4 + size
    return out


def difference(a, b):
    if len(a) != len(b):
        return f"{len(a) // 4} numbers in llama.cpp, {len(b) // 4} in llama.blood"
    pairs = [(i // 4, struct.unpack_from("<f", a, i)[0], struct.unpack_from("<f", b, i)[0]) for i in range(0, len(a), 4) if a[i : i + 4] != b[i : i + 4]]
    # The sign and the spare bits of "not a number" depend on the compiler, and nothing that follows looks at them.
    pairs = [(i, x, y) for i, x, y in pairs if x == x or y == y]
    if not pairs:
        return None
    return f"{len(pairs)} of {len(a) // 4} numbers, first at {pairs[0][0]}, by up to {max(abs(x - y) for _, x, y in pairs):.3g}"


def run_samples(args):
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        cases = list(make_sounds(rng, args.count, folder, args.files))
        for i, (_, data) in enumerate(cases):
            (folder / f"{i}.bin").write_bytes(data)
        (folder / "list.txt").write_text("".join(f"{folder}/{i}.bin\n" for i in range(len(cases))))
        subprocess.run([args.ref, folder / "list.txt", folder / "ref"], check=True)
        subprocess.run([args.tool, "sound", folder / "list.txt", folder / "ours"], check=True)
        ref, ours = (split_sounds((folder / name).read_bytes()) for name in ("ref", "ours"))
    if len(ref) != len(cases) or len(ours) != len(cases):
        sys.exit(f"{len(cases)} files, but {len(ref)} and {len(ours)} results")
    wrong = 0
    for i, ((name, data), a, b) in enumerate(zip(cases, ref, ours)):
        if a == b or not (note := difference(a, b)):
            continue
        wrong += 1
        if wrong <= args.show:
            print(f"{i} {name}: {note}")
        if args.keep:
            pathlib.Path(args.keep, f"{i}.bin").write_bytes(data)
    print(f"{len(cases) - wrong}/{len(cases)} files the same ({sum(1 for r in ref if r)} readable)")
    return wrong == 0


def run_encode(args):
    rng = random.Random(args.seed)
    wrong = 0
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        for i in range(args.count):
            seconds = [2.0, 31.5, 0.05, 30.0][i] if i < 4 else rng.uniform(0.01, 70)
            rate = rng.choice([16000, 16000, 24000])
            values = tone(rng, max(1, int(seconds * rate)), 1, rate)
            data = struct.pack(f"<{len(values)}h", *(round(v * 32767) for v in values))
            (folder / "sound.wav").write_bytes(riff([(b"fmt ", struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)), (b"data", data)]))
            (folder / "list.txt").write_text(f"{folder}/sound.wav\n")
            prompt = rng.choice(["<__media__>", "What do you hear? <__media__>", "<|start_header_id|>user<|end_header_id|>\n\n<__media__> Hi!<|eot_id|>"])
            subprocess.run([args.ref, args.model, args.mmproj, folder / "sound.wav", prompt, folder, str(args.threads)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([args.tool, "encode", folder / "list.txt", folder / "ours", args.mmproj, "--threads", str(args.threads)], check=True)
            subprocess.run([args.tool, "prompt", folder / "list.txt", folder / "chunks", args.mmproj, args.model, "--text", prompt], check=True)
            ref, ours = (folder / "embeddings.f32").read_bytes(), (folder / "ours").read_bytes()
            same_prompt = (folder / "chunks.txt").read_bytes() == (folder / "chunks").read_bytes()
            good = ref == ours and len(ref) > 0
            wrong += not (good and same_prompt)
            note = "the same" if good else f"DIFFERENT: {difference(ref, ours)}"
            print(f"{seconds:.2f} s at {rate} Hz: {len(ref) // 4} numbers, {note}{'' if same_prompt else ', and the prompt is DIFFERENT'}", flush=True)
    print(f"{args.count - wrong}/{args.count} sounds the same")
    return wrong == 0


def run_golden(args):
    rng = random.Random(args.seed)
    ref_sound = args.ref_sound
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)

        def samples(data):
            (folder / "sound").write_bytes(data)
            (folder / "list.txt").write_text(f"{folder}/sound\n")
            subprocess.run([ref_sound, folder / "list.txt", folder / "samples"], check=True)
            return split_sounds((folder / "samples").read_bytes())[0]

        # One small file of each kind of WAV, for each number of channels in FLAC, and for each rate in MP3.
        whole = {}
        for i in range(600):
            name, data = wav(rng) if i % 2 else packed(rng, folder) or ("none", bytes(9999))
            words = name.split()
            # ffmpeg leaves 8 KB empty in FLAC files.
            if len(data) < (11000 if words[0] == "flac" else 5000):
                whole.setdefault((words[0], words[2 if words[0].startswith("mp") else 1]), (name, data))
        cases = list(whole.values())
        cases += [(f"damaged {name}", damage(rng, data)) for name, data in cases]
        out = []
        for name, data in cases:
            values = samples(data)
            # The sign of "not a number" depends on the compiler.
            if not any(v != v for v in struct.unpack(f"<{len(values) // 4}f", values)):
                out.append({"name": name, "file": base64.b64encode(data).decode(), "count": len(values) // 4,
                            "samples": hashlib.sha256(values).hexdigest(), "vectors": ""})
        for seconds in (0.4, 31):
            raw = struct.pack(f"<{int(seconds * 8000)}f", *tone(rng, int(seconds * 8000), 1, 8000))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "8000", "-ac", "1", "-i", "-", "-b:a", "8k", str(folder / "made.mp3")], input=raw, check=True)
            data = (folder / "made.mp3").read_bytes()
            values = samples(data)
            subprocess.run([args.ref, args.model, args.mmproj, folder / "sound", "<__media__>", folder, "4"], check=True, stdout=subprocess.DEVNULL)
            out.append({"name": f"{seconds} s", "file": base64.b64encode(data).decode(), "count": len(values) // 4,
                        "samples": hashlib.sha256(values).hexdigest(), "vectors": hashlib.sha256((folder / "embeddings.f32").read_bytes()).hexdigest()})
    pathlib.Path(args.out).write_text("[\n" + ",\n".join(json.dumps(c) for c in out) + "\n]\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(out)} sounds to {args.out}, {sum(1 for c in out if c['count'])} of them readable")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["samples", "encode", "golden"])
    parser.add_argument("--tool", help="tools/vision, built")
    parser.add_argument("--ref", required=True, help="ref_sound or ref_vision, built")
    parser.add_argument("--ref-sound", help="ref_sound, for golden")
    parser.add_argument("--out", help="the file to write, for golden")
    parser.add_argument("-m", "--model", help="the text model, for encode and golden")
    parser.add_argument("--mmproj", help="the audio model, for encode and golden")
    parser.add_argument("--files", help="folder of more sound files to compare")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, help="300 for samples, 4 for encode")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--show", type=int, default=10, help="how many differences to describe")
    parser.add_argument("--keep", help="folder for the files that differ")
    args = parser.parse_args()
    if args.stage != "samples" and not (args.model and args.mmproj):
        parser.error("this stage needs -m and --mmproj")
    if args.stage == "golden" and not (args.ref_sound and args.out):
        parser.error("golden needs --ref-sound and --out")
    if args.stage != "golden" and not args.tool:
        parser.error("this stage needs --tool")
    args.count = args.count or (300 if args.stage == "samples" else 4)
    sys.exit(0 if {"samples": run_samples, "encode": run_encode, "golden": run_golden}[args.stage](args) else 1)


if __name__ == "__main__":
    main()
