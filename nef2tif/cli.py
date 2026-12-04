"""Command line:  python -m nef2tif.cli [options] FILES_OR_FOLDERS..."""
import argparse
import sys
import threading
import time

from . import convert


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nef2tif", description="Convert Nikon NEF raw files to 16-bit TIFF.")
    ap.add_argument("inputs", nargs="+", help="NEF files and/or folders (searched recursively)")
    ap.add_argument("-o", "--out", help="output folder (default: a 'TIFF' subfolder next to each NEF)")
    ap.add_argument("-c", "--colorspace", choices=["srgb", "adobe", "prophoto"], default="srgb")
    ap.add_argument("-l", "--look", choices=["camera", "neutral"], default="camera",
                    help="camera = Nikon/NX Studio look (default); neutral = flat, unrendered")
    ap.add_argument("--no-crop", action="store_true", help="keep the 8 px sensor border Nikon crops off")
    ap.add_argument("-z", "--zip", action="store_true", help="ZIP-compress (smaller files, slower)")
    ap.add_argument("-j", "--jobs", type=int, help="files converted at once (default: auto)")
    ap.add_argument("-t", "--threads", type=int, help="compute threads (default: all cores)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    srcs = convert.find_raws(a.inputs)
    if not srcs:
        print("no .nef files found", file=sys.stderr)
        return 2
    opts = convert.Options(colorspace=a.colorspace, look=a.look, crop=not a.no_crop,
                           compress=a.zip, out_dir=a.out)
    plan = convert.plan_outputs(srcs, opts)
    conv = convert.Converter(a.threads)
    t = time.perf_counter()
    conv.warmup()
    if not a.quiet:
        print(f"{len(plan)} files, ready in {time.perf_counter() - t:.1f}s", flush=True)

    done = [0]
    lock = threading.Lock()
    t0 = time.perf_counter()

    def on_result(r):
        with lock:
            done[0] += 1
            if not r.ok:
                print(f"FAILED {r.src}: {r.error}", file=sys.stderr, flush=True)
            elif not a.quiet:
                el = time.perf_counter() - t0
                print(f"[{done[0]}/{len(plan)}] {r.src.name} -> {r.dst}  ({r.seconds:.2f}s, "
                      f"{done[0] / el:.1f} files/s)", flush=True)

    try:
        results = conv.run(plan, opts, on_result=on_result, workers=a.jobs)
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    el = time.perf_counter() - t0
    ok = sum(r.ok for r in results)
    gb = sum(r.bytes_out for r in results) / 1e9
    print(f"done: {ok}/{len(plan)} files in {el:.2f}s = {ok / el:.2f} files/s, {gb:.2f} GB written")
    return 0 if ok == len(plan) else 1


if __name__ == "__main__":
    sys.exit(main())
