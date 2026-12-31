# receipt_keys.d

Input of the offline kernel verifiers (`tools/offline/kernel-verifiers`). No server, no proof and no premise reads it.

One file per target and family, `<target-slug>-<family>.txt`: one line per kernel row, `<target> <entry> <key_hex>`, where
`key_hex` is the lowercase hex of the key's canonical JSON. `schema/kv_clean.py` there reads the lines and looks for each
row's sealed record in `../receipts.d`. Nothing on `main` writes these files; the runner that did is
`archive/pre-v11-cutover:coral/tools/offline/clean-receipts`. Never edit a key file by hand.
