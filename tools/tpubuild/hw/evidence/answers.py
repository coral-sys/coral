#!/usr/bin/env python3
"""answers.py plant|join|split OUT: one position lost behind the pause of a put-off request; all answers into one file for the judge; the judged ones back into a file each."""
import glob, json, os, sys


def main(what, out):
    if what == "plant":  # resumed one position off: the first word behind the pause is lost, and all later ones stand one place early
        for o in map(json.loads, open(f"{out}/answers-main.jsonl")):
            if o.get("resumed") and o["resumed"] + 1 < len(o["words"]):
                o["words"].pop(o["resumed"])
                with open(f"{out}/answers-resumed.jsonl", "w") as to:
                    to.write(json.dumps(o) + "\n")
                break
    elif what == "join":
        with open(f"{out}/all.jsonl", "w") as to:
            for f in sorted(glob.glob(f"{out}/answers-*.jsonl")):
                for o in map(json.loads, open(f)):
                    if o["words"]:
                        to.write(json.dumps(dict(o, file=os.path.basename(f)[8:-6])) + "\n")
    else:
        to = {}
        for l in open(f"{out}/all-judged.jsonl"):
            to.setdefault(json.loads(l)["file"], []).append(l)
        for f, ls in to.items():
            with open(f"{out}/judged-{f}.jsonl", "w") as h:
                h.writelines(ls)


if __name__ == "__main__":
    main(*sys.argv[1:])
