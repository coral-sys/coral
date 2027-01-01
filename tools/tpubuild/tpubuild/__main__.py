"""`build` compiles texts into a folder; `verify` reads a folder again. Exit 1: refused, with the reason."""
import argparse
import pathlib
import sys

from tpubuild import manifest
from tpubuild.compiler import WHOLE_SUMS
from tpubuild.folder import Refused, unnamed
from tpubuild.targets import TARGETS


def main() -> int:
    parser = argparse.ArgumentParser(prog="tpubuild", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--target", required=True, choices=sorted(TARGETS))
    build.add_argument("--out", required=True, type=pathlib.Path)
    build.add_argument("--jobs", type=int, default=6, help="compiles side by side")
    build.add_argument("--names", type=pathlib.Path, help="lines `<name> <sha256 of its text>`; writes the files that a server's start reads by name")
    build.add_argument("--wide-sums", action="append", default=[], metavar="SHA256", help="this one text may add float parts over the chips in another type than bf16 on v6e; the manifest says how many, and how many of them the compiler takes apart. It costs time and nothing of what is believed; the model's page has to say both numbers")
    build.add_argument("--stores-stay", action="append", default=[], metavar="SHA256", help="libtpu is told to leave this text's kept arrays in the large memory, by their sizes: for a program that would else carry small stores whole into the fast memory and back. The manifest says so")
    build.add_argument("texts", nargs="+", type=pathlib.Path, help="files <sha256>.mlir, or folders of them")
    verify = commands.add_parser("verify")
    verify.add_argument("folder", type=pathlib.Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            made, compiled = manifest.build(args.texts, args.target, args.out, args.jobs, args.names, args.wide_sums, args.stores_stay)
            for p in made["programs"]:
                for i, n in p["copied_bytes"].items():
                    print(f"build: {p['text_sha256']} brings argument {i}, a small kept array, into the fast memory or back {p['copies'][i]} times a call: {n} bytes")
                for kind, n in p["wide_sums"].items():
                    print(f"build: {p['text_sha256']} adds over the chips in another type than bf16: {n} x {kind}; {p['wide_sums_apart']} of its wide sums are taken apart")
            if TARGETS[args.target].generation in WHOLE_SUMS:
                print(f"build: {sum(p['whole_sums'] for p in made['programs'])} sums of float parts over the chips in bf16, all whole")
            else:
                print(f"build: whether sums over the chips are whole and in bf16 is not asked of {TARGETS[args.target].generation}")
            print(f"build: {compiled} compiled, {len(made['programs']) - compiled} kept")
        else:
            made = manifest.verify(args.folder)
            print(f"verify: {len(made['programs'])} of {len(made['programs'])} files take and give what the manifest says, by type, lengths, layout and storage given over")
            for file in unnamed(args.folder, made):
                print(f"verify: NOT READ, the manifest does not name it: {file}")
    except Refused as e:
        print(f"tpubuild: refused: {e}", file=sys.stderr)
        return 1
    print(f"{args.command}: {len(made['programs'])} programs for {made['mesh']}, libtpu {made['libtpu']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
