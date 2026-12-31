# h100-live receipts

One sealed litmus receipt per deployed h100-live row, `<role>.litmus`, recorded by `kv_schema.py record` from an
H100 litmus run's `RESULT` lines (the burst: `archive/pre-v11-cutover:coral/tests/hardware/bench/h100-burst.md`). Each receipt's key is the row's
seven-field key, `entry` (the row's role) included, so every row has its own receipt and boot's Kernel Contract Discharge looks each one up
by its row's key digest (`archive/pre-v11-cutover:coral/engines/clean/deploy/src/evidence/receipts.rs`, generated from the receipts here).
