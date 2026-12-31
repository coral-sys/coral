# The picture encoder on one MI210

Gemma 3's vision tower and projector, whole, on one MI210: from our own kernel objects and the pinned hipBLASLt, held against the authors' code. It is a test program. No server runs it, and nothing it shows is proved.

| File | What it is |
|---|---|
| `encoder.py` | our encoder: 357 launches a picture, the judge, the time by kernel, ten planted mistakes |
| `authors.py` | the authors' encoder (transformers) on a set of pictures. It writes the reference folder and the limit |
| `lt_g3v_proj4b_m256_8c4e3458.manifest` | the library's pick for the 4B's last product (2,560 wide). No plan names it; the 27B's is 5,376 wide |

The weights are Gemma 3 4B's. The 27B's vision tower is the same, byte for byte (437 of 439 tensors); only the last norm's weight and the last product, which is 5,376 wide, are its own.

## The limit

d of a picture is the root mean square of (ours - authors in 32 bits) over that of the authors' rows. e is the same for one of its 256 rows. All limits come from the authors' own 16-bit run on the same pictures:

- the median d over the pictures: at most 1.25 times theirs
- the 99th percentile of all e: at most 1.25 times theirs
- the largest e: at most 1.5 times theirs
- for one picture, d after the patches and after layers 1, 2, 14 and 27: at most 1.25 times theirs

The authors' second attention (`eager`) in 16 bits must pass the first three of these, or `authors.py` gives none.

**What it cannot see.** 16 bits alone move a picture's rows by 2 to 14 %, and a single row by up to 80 %. A small fault near the end of the tower can hide in that.

## Order of a judged run

1. `authors.py` runs on pictures that no program of ours has seen.
2. The sums of pictures, limit, objects and program are written down.
3. `encoder.py --faults` runs once. If it fails, it has failed: find the cause, then take new pictures.

Each program's head names the environment it needs. The Python of `encoder.py` needs numpy alone, `authors.py` runs in vLLM's ROCm image.
