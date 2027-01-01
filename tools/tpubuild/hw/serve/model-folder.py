#!/usr/bin/env python3
"""model-folder.py <checkpoint folder> <new folder>: links to the checkpoint's files, and a config.json of its own without three words of the uploader that Coral's reader does not know.
They say nothing of the model: a name, the padding token (no request is padded) and a mark of the upload. Any other word stays, so Coral still refuses what it does not know."""
import json, os, sys
SAYS_NOTHING = {"_name_or_path", "pad_token_id", "unsloth_fixed"}
of, to = map(os.path.abspath, sys.argv[1:3])
os.makedirs(to)
for f in sorted(os.listdir(of)):
    if not f.startswith(".") and f != "config.json":
        os.symlink(os.path.join(of, f), os.path.join(to, f))
c = json.load(open(os.path.join(of, "config.json")))
gone = sorted(SAYS_NOTHING & c.keys())
json.dump({k: v for k, v in c.items() if k not in SAYS_NOTHING}, open(os.path.join(to, "config.json"), "w"), indent=2)
print(f"{to}: {len(os.listdir(to))} files, config.json without {gone}")
