# Release burn-down entries

The owner and target of every release blocker the release check reports (archive/pre-v11-cutover:coral/tools/release_claim.py; no release check runs until the new engine's release flow lands), one file per blocker. The file is
named by the blocker's key: lower case, each run of characters outside `[a-z0-9]` one `-`, then `.toml`
(`row:kernel-abi-extract` is `row-kernel-abi-extract.toml`). It holds three fields:

```toml
key = "row:kernel-abi-extract"
owner = "lead4-engine-state"
target = "Thu 2026-12-17 18:00 PT: the ABI read from the code object"
```

The number of an open item (`archive/pre-v11-cutover:coral/docs/guarantee.d/05-open.d/<group>-<n>-<slug>.md`; the open items moved out with the pre-v11 cut) is its id: one item, one file, one
entry. Two files with one number fail lint, whatever their slugs; the newer item takes a free number.

A blocker without its file fails lint (step `release`), and so does a file whose blocker is gone: delete it in the
change that closes the gap. The gate prints the file name a missing entry needs.

The owner is an active lead, one of the names in [`../leads.toml`](../leads.toml), chosen by what must become true, not
by who first wrote the entry. The target starts with the date the lead gave (`Thu 2026-12-17 18:00 PT`; a date alone
means the end of that day): that is the entry's due time. A guarantee paragraph that is a blocker ends with one owner
sentence naming the same lead and due time, plus the worker: `Owner: lead4-engine-state (e2e-legacy-cut), Thu 2026-12-17 18:00
PT.` (`worker TBD` while the lead has not named one). A change that adds or edits an entry must give it a due time after
now; overdue entries are listed by `release_claim.py --list` and by the main burn-down job.
