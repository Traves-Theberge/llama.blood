#!/usr/bin/env python3
"""Compares what llama.blood makes of pictures with llama.cpp, exactly.

    vision_suite.py pixels --tool vision_tool --ref ref_pixels [--count 400] [--seed 1]
    vision_suite.py encode --tool vision_tool --ref ref_vision -m model.gguf --mmproj mmproj.gguf [--count 6]

`pixels` makes PNG and JPEG files of every kind, and damaged copies of them, and compares the pixels that both
read. `encode` makes pictures of several sizes and compares the tokens around
them in a prompt and the vectors that a vision model turns them into.
Both need Pillow.

    vision_suite.py golden --ref-pixels ref_pixels --ref ref_vision -m models/arch/llama-bias.gguf --mmproj models/arch/vision.gguf \\
        --out parity/fixtures/golden/ref_vision.json

`golden` writes what llama.cpp makes of a few small pictures with the tiny models of make_models.py, for the unit tests. The references are built from ref_pixels.cpp and ref_vision.cpp.
"""
import argparse
import base64
import hashlib
import io
import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import zlib


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(rng, width, height, colour, depth, interlaced):
    """A PNG file with random samples and filters. Pillow can't write all of these."""
    samples = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]
    smooth = rng.random() < 0.5

    def rows(w, h):
        size = (w * samples * depth + 7) // 8
        out = bytearray()
        for y in range(h):
            out.append(rng.randrange(5))
            out += bytes((x + y) & 255 for x in range(size)) if smooth else rng.randbytes(size)
        return bytes(out)

    if interlaced:
        passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
        raw = b"".join(rows((width - x + dx - 1) // dx, (height - y + dy - 1) // dy)
                       for x, y, dx, dy in passes if width > x and height > y)
    else:
        raw = rows(width, height)
    packed = zlib.compress(raw, rng.randrange(10))
    out = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, interlaced))
    if rng.random() < 0.3:
        out += png_chunk(b"tEXt", b"Comment\0" + rng.randbytes(9))
    if colour == 3:
        # Sometimes too short for the pixels: the missing colours are black.
        colours = rng.randrange(1, (1 << depth) + 1)
        out += png_chunk(b"PLTE", rng.randbytes(colours * 3))
        if rng.random() < 0.5:
            out += png_chunk(b"tRNS", rng.randbytes(rng.randrange(colours + 1)))
    elif colour in (0, 2) and rng.random() < 0.3:
        out += png_chunk(b"tRNS", rng.randbytes(samples * 2))
    cut = rng.randrange(len(packed) + 1)
    return out + png_chunk(b"IDAT", packed[:cut]) + png_chunk(b"IDAT", packed[cut:]) + png_chunk(b"IEND", b"")


def jpeg(rng, width, height):
    from PIL import Image

    mode = rng.choice(["RGB", "RGB", "RGB", "RGB", "L", "CMYK"])
    bands = len(mode) if mode != "L" else 1
    kind = rng.randrange(3)
    if kind == 0:
        image = Image.frombytes(mode, (width, height), rng.randbytes(width * height * bands))
    else:
        small = (max(1, width // 9), max(1, height // 9))
        image = Image.frombytes(mode, small, rng.randbytes(small[0] * small[1] * bands)).resize((width, height), Image.BICUBIC)
    options = {"quality": rng.choice([1, 5, 20, 50, 75, 90, 95, 100]), "progressive": rng.random() < 0.5, "optimize": rng.random() < 0.5}
    if mode == "RGB":
        options["subsampling"] = rng.choice(["4:4:4", "4:2:2", "4:2:0"])
        if rng.random() < 0.15:
            options["keep_rgb"] = True
            options["subsampling"] = "4:4:4"
    if rng.random() < 0.3:
        options["restart_marker_blocks"] = rng.randrange(1, 9)
    out = io.BytesIO()
    image.save(out, "JPEG", **options)
    return out.getvalue()


def reshape(rng, data):
    """Changes how many samples the file says its colours have. The pixels are nonsense, but can still be read."""
    data = bytearray(data)
    at = next(i for i in range(len(data)) if data[i] == 0xFF and data[i + 1] in (0xC0, 0xC2))
    for i in range(data[at + 9]):
        data[at + 11 + i * 3] = rng.choice([1, 1, 2, 4]) * 16 + rng.choice([1, 1, 2, 4])
    return bytes(data)


def damage(rng, data):
    data = bytearray(data)
    if rng.random() < 0.4:
        return bytes(data[: rng.randrange(len(data))])
    for _ in range(rng.choice([1, 1, 2, 5])):
        data[rng.randrange(2, len(data))] = rng.choice([0, 0xFF, rng.randrange(256)])
    return bytes(data)


def make_pictures(rng, count):
    """Pairs of a description and a file."""
    kinds = [(0, d) for d in (1, 2, 4, 8, 16)] + [(3, d) for d in (1, 2, 4, 8)] + [(c, d) for c in (2, 4, 6) for d in (8, 16)]
    for colour, depth in kinds:
        for interlaced in (0, 1):
            for _ in range(3):
                width, height = rng.randrange(1, 40), rng.randrange(1, 40)
                yield f"png colour {colour} depth {depth} interlaced {interlaced} {width}x{height}", png(rng, width, height, colour, depth, interlaced)
    for i in range(count):
        width, height = rng.randrange(1, 70), rng.randrange(1, 70)
        yield f"jpeg {i} {width}x{height}", jpeg(rng, width, height)
        yield f"reshaped jpeg {i} {width}x{height}", reshape(rng, jpeg(rng, width, height))
    for i in range(count):
        width, height = rng.randrange(1, 40), rng.randrange(1, 40)
        colour, depth = rng.choice(kinds)
        whole = jpeg(rng, width, height) if i % 4 else png(rng, width, height, colour, depth, rng.randrange(2))
        yield f"damaged {'jpeg' if i % 4 else 'png'} {i} {width}x{height}", damage(rng, whole)


def split_pictures(data):
    at, out = 0, []
    while at < len(data):
        width, height = struct.unpack_from("<II", data, at)
        size = width * height * 3
        out.append((width, height, data[at + 8 : at + 8 + size]))
        at += 8 + size
    return out


def run_pixels(args):
    rng = random.Random(args.seed)
    cases = list(make_pictures(rng, args.count))
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        for i, (_, data) in enumerate(cases):
            (folder / f"{i}.bin").write_bytes(data)
        listing = folder / "list.txt"
        listing.write_text("".join(f"{folder}/{i}.bin\n" for i in range(len(cases))))
        subprocess.run([args.ref, listing, folder / "ref"], check=True)
        subprocess.run([args.tool, "pixels", listing, folder / "ours"], check=True)
        ref, ours = (split_pictures((folder / name).read_bytes()) for name in ("ref", "ours"))
        if len(ref) != len(cases) or len(ours) != len(cases):
            sys.exit(f"{len(cases)} pictures, but {len(ref)} and {len(ours)} results")
        wrong = 0
        for i, ((name, data), a, b) in enumerate(zip(cases, ref, ours)):
            if a == b:
                continue
            wrong += 1
            if wrong <= args.show:
                off = [j for j, (x, y) in enumerate(zip(a[2], b[2])) if x != y]
                print(f"{name}: llama.cpp {a[0]}x{a[1]}, llama.blood {b[0]}x{b[1]}, {len(off)} bytes differ, first {off[:1]}")
                if args.keep:
                    pathlib.Path(args.keep, f"{i}.bin").write_bytes(data)
    read = sum(1 for r in ref if r[0])
    print(f"{len(cases) - wrong}/{len(cases)} pictures the same ({read} readable)")
    return wrong == 0


def make_scene(rng, width, height):
    """A picture with large and small details, as a PNG file."""
    from PIL import Image

    small = Image.frombytes("RGB", (max(1, width // 40), max(1, height // 40)),
                            rng.randbytes(max(1, width // 40) * max(1, height // 40) * 3)).resize((width, height), Image.BICUBIC)
    noise = Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))
    out = io.BytesIO()
    Image.blend(small, noise, rng.choice([0.0, 0.1, 0.5])).save(out, "PNG")
    return out.getvalue()


def run_encode(args):
    rng = random.Random(args.seed)
    # One for each way that tiles can be laid out, and then random ones.
    sizes = [(512, 512), (100, 60), (1100, 500), (400, 1030)]
    sizes = (sizes + [(rng.randrange(1, 1500), rng.randrange(1, 1100)) for _ in range(args.count)])[: args.count]
    wrong = 0
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        for width, height in sizes:
            (folder / "picture.png").write_bytes(make_scene(rng, width, height))
            (folder / "list.txt").write_text(f"{folder}/picture.png\n")
            prompt = rng.choice(["<__media__>", "What is <__media__> this?", "<|im_start|>User:<__media__>Hi!<end_of_utterance>\nAssistant:"])
            subprocess.run([args.ref, args.model, args.mmproj, folder / "picture.png", prompt, folder, str(args.threads)],
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run([args.tool, "encode", folder / "list.txt", folder / "ours", args.mmproj, "--threads", str(args.threads)], check=True)
            ref, ours = (folder / "embeddings.f32").read_bytes(), (folder / "ours").read_bytes()
            same_prompt = True
            if not args.vectors_only:
                subprocess.run([args.tool, "prompt", folder / "list.txt", folder / "chunks", args.mmproj, args.model, "--text", prompt], check=True)
                same_prompt = (folder / "chunks.txt").read_bytes() == (folder / "chunks").read_bytes()
            good = ref == ours and len(ref) > 0
            wrong += not (good and same_prompt)
            note = "the same"
            if len(ref) != len(ours):
                note = f"DIFFERENT: {len(ref) // 4} numbers in llama.cpp, {len(ours) // 4} in llama.blood"
            elif not good:
                pairs = [(struct.unpack_from("<f", ref, i)[0], struct.unpack_from("<f", ours, i)[0])
                         for i in range(0, len(ref), 4) if ref[i : i + 4] != ours[i : i + 4]]
                note = f"DIFFERENT: {len(pairs)} numbers, by up to {max(abs(a - b) for a, b in pairs):.3g}"
            print(f"{width}x{height}: {len(ref) // 4} numbers, {note}{'' if same_prompt else ', and the prompt is DIFFERENT'}", flush=True)
    print(f"{len(sizes) - wrong}/{len(sizes)} pictures the same")
    return wrong == 0


def run_golden(args):
    rng = random.Random(args.seed)
    # Every kind of picture, a few that are damaged, and some shapes that become several tiles.
    cases = [(name, data) for name, data in make_pictures(rng, 12)][::5]
    cases += [(f"scene {w}x{h}", make_scene(rng, w, h)) for w, h in [(96, 96), (20, 13), (170, 40), (60, 230), (147, 151)]]
    out = []
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        for name, data in cases:
            (folder / "picture").write_bytes(data)
            (folder / "list.txt").write_text(f"{folder}/picture\n")
            subprocess.run([args.ref_pixels, folder / "list.txt", folder / "pixels"], check=True)
            width, height, pixels = split_pictures((folder / "pixels").read_bytes())[0]
            case = {"name": name, "file": base64.b64encode(data).decode(), "width": width, "height": height,
                    "pixels": hashlib.sha256(pixels).hexdigest(), "vectors": ""}
            if name.startswith("scene"):
                subprocess.run([args.ref, args.model, args.mmproj, folder / "picture", "<__media__>", folder, "4"], check=True, stdout=subprocess.DEVNULL)
                case["vectors"] = hashlib.sha256((folder / "embeddings.f32").read_bytes()).hexdigest()
            out.append(case)
    pathlib.Path(args.out).write_text("[\n" + ",\n".join(json.dumps(c) for c in out) + "\n]\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(out)} pictures to {args.out}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["pixels", "encode", "golden"])
    parser.add_argument("--tool", help="tools/vision, built")
    parser.add_argument("--ref", required=True, help="ref_pixels or ref_vision, built")
    parser.add_argument("-m", "--model", help="the text model, for encode")
    parser.add_argument("--mmproj", help="the vision model, for encode")
    parser.add_argument("--ref-pixels", help="ref_pixels, for golden")
    parser.add_argument("--vectors-only", action="store_true", help="for models whose vocabulary has no tokens for pictures")
    parser.add_argument("--out", help="the file to write, for golden")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, help="400 for pixels, 6 for encode")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--show", type=int, default=10, help="how many differences to describe")
    parser.add_argument("--keep", help="folder for the files that differ")
    args = parser.parse_args()
    if args.stage != "pixels" and not (args.model and args.mmproj):
        parser.error("this stage needs -m and --mmproj")
    args.count = args.count or (400 if args.stage == "pixels" else 6)
    stages = {"pixels": run_pixels, "encode": run_encode, "golden": run_golden}
    sys.exit(0 if stages[args.stage](args) else 1)


if __name__ == "__main__":
    main()
