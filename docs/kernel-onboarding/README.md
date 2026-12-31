# What each kernel cost to onboard

One file a kernel, so that two onboardings never meet in one file. The skill `onboard-kernel` says when to write one;
`python3 coral/tools/onboarding_report.py` reads them all and exits 1 while something must be repaired before the next kernel.

`<entry>.toml`, landed with the kernel:

```toml
entry = "ind_267af156"                 # the manifest's entry
contracts = ["gated_act::gated_act"]   # <file>::<function> of each contract this work wrote or gave a build
device = "hip:gfx90a"
date = 2026-12-24
case = "known"                         # build | known | new
agent = "km1-example"

[minutes]                              # work, without queue time
source = 6
build = 9
contract = 12
checks = 4
oracle = 0
hardware = 8
land = 7

[lines]                                # written by hand
contract = 13
part = 0
oracle = 0
other = 0

[scaffold]
slots = 3
filled = 1
corrected = 0                          # filled by the tool, wrong, changed by hand

[[outside]]                            # each file touched outside the allowed set
path = "coral/tools/kbuild/gfx90a_rebuild.py"
why = "the recipe had no field for the cache flag"

[[fault]]                              # each fault made on the way, and what caught it
what = "grid counted rows, not elements"
caught = "check"                       # compile | check | dry-run | hardware | review

[[friction]]                           # anything over five minutes
kind = "build"                         # scaffold | language | part | build | oracle | skill | infra
minutes = 11
note = "the image pull was not in the recipe"
```

`fix-<what>.toml`, landed with the repair a trigger asked for, in the repair's own pull request. A kernel's log cannot hold
`fixes`:

```toml
date = 2026-12-24
change = "#00000"                      # that pull request
fixes = ["ind_267af156:outside"]       # as onboarding_report.py prints it
```
