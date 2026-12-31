# Live sampling check: device sampler kernel

`sample.cuh` is a device sampler kernel: a seeded Gumbel-Max rule (temperature only) in integers.
`sample_dump.cu` compares its tokens with a CPU sampler's. No serving path launches it.

`sample_dump.cu` runs it on a dump of rows that a live engine read back, each with a CPU sampler's token. No program in
this tree writes such a dump. The program prints, per mode and batch size, the rows,
the kernel's mismatches against the CPU sampler's token, and the median time of a launch pair at that batch size.

    nvcc -O3 -arch=sm_90 -o sample_dump sample_dump.cu && ./sample_dump DUMP

`rule_pick_bench.cu` times the full device sampler (`std/kernels/h100/images/rule_pick.cuh`: temperature, top-k,
top-p, min-p, masks) at 1, 16 and 32 rows, beside `sample.cuh` on the same rows for greedy and temperature-only
settings (whose picks it cross-checks). It is no check of the rule pick.

    nvcc -O3 -arch=sm_90a -o rule_pick_bench rule_pick_bench.cu && ./rule_pick_bench zipf|uniform|dump DUMP
