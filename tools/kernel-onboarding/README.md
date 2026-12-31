# Kernel onboarding cost logs

A kernel's onboarding may leave its own TOML file in this directory so concurrent kernel onboardings never conflict in one file. Run `python3 tools/onboarding_report.py` to summarize all logs; it exits with status 1 if any logged friction or out-of-scope edit still needs a fix before the next kernel.

## Kernel log (`<entry>.toml`)

Landed with the kernel:

```toml
entry = "ind_267af156"                 # manifest entry ID
contracts = ["gated_act::gated_act"]   # <file>::<function> of each contract added or given a build
device = "hip:gfx90a"
date = 2026-12-24
case = "known"                         # build | known | new
agent = "author-id"

[minutes]                              # active work, excluding queue time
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
corrected = 0                          # filled by tool incorrectly and edited by hand

[[outside]]                            # each file touched outside the allowed set
path = "tools/kbuild/gfx90a_rebuild.py"
why = "the recipe had no field for the cache flag"

[[fault]]                              # each fault encountered and what caught it
what = "grid counted rows, not elements"
caught = "check"                       # compile | check | dry-run | hardware | review

[[friction]]                           # any step taking over five minutes
kind = "build"                         # scaffold | language | part | build | oracle | skill | infra
minutes = 11
note = "the image pull was not in the recipe"
```

## Repair log (`fix-<what>.toml`)

Landed in the pull request that resolves a flagged issue. A kernel log cannot contain `fixes`:

```toml
date = 2026-12-24
change = "#00000"                      # pull request reference
fixes = ["ind_267af156:outside"]       # identifier printed by onboarding_report.py
```
