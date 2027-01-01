"""The sizes of attention over pages. A new size is one more line of `SIZES`."""
import dataclasses
import fractions
import functools

import jax

from kernels.attention import kernel
from kernels.attention.steps import steps, steps_with_pictures
from tpubuild.lower import Kernel


@dataclasses.dataclass(frozen=True)
class Size:
    """One chip's. The block sizes of prompts are upstream's formula (`get_default_block_sizes`), and a test says so. Those of
    requests of one row are `WIDE`: `times.py` has shown on a chip that this is faster than the formula's `FORMULA`."""

    generation: str
    H: int  # query heads
    G: int  # heads of keys and values
    D: int  # width of a head
    C: int  # positions of a page
    R: int  # rows of the step
    Q: int  # requests
    M: int  # pages of a request
    P: int  # pages of the pool
    running: kernel.Blocks
    prompts: kernel.Blocks
    #: the kernel's words, as its `attend_paged_read` explains them
    divisor: int | None = None
    window: int = 0
    keys_before_values: bool = False
    vector_memory: int = kernel.VECTOR_MEMORY

    @property
    def name(self) -> str:
        own = (f"w{self.window}" if self.window else "") + (f"s{self.divisor}" if self.divisor else "")
        return f"h{self.H}g{self.G}d{self.D}_c{self.C}r{self.R}q{self.Q}m{self.M}p{self.P}{own}_bf16_{self.generation}"

    @property
    def sizes(self) -> dict[str, int]:
        return {n: getattr(self, n) for n in "HGDCRQMP"}

    @property
    def blocks(self) -> dict[str, kernel.Blocks]:
        return dict(running=self.running, prompts=self.prompts)

    @property
    def form(self) -> dict:
        """What the kernel is told beside its blocks, and the twin too."""
        return dict(divisor=self.divisor, window=self.window, keys_before_values=self.keys_before_values)

    @property
    def told(self) -> dict:
        """All that the kernel is told."""
        return self.blocks | self.form | dict(vector_memory=self.vector_memory)

    def shapes(self):
        return kernel.shapes(**self.sizes)


FORMULA = (1, 8192, 1, 8192)  # for requests of 64 pages
FORMULA_OF_TWO = (1, 16384, 1, 16384)  # two key heads, 1,024 pages a request
WIDE = (1, 2048, 1, 2048)
LONG = (1, 4096, 1, 4096)
MANY = (1, 4096, 1, 2048)  # for steps of up to 256 running requests, whose texts may be short

SIZES = [
    # Llama 3.1 8B, cut over 8 chips
    *(Size("v5e", H=4, G=1, D=128, C=128, R=rows, Q=32, M=64, P=2048, running=WIDE, prompts=prompts)
      for rows, prompts in ((32, (16, 1024, 16, 512)), (512, (256, 1024, 128, 512)))),
    # Llama on eight v6e chips, for up to 256 requests of up to 131,072 tokens each: 512 pages of 256 tokens; and steps with lists for 32 requests alone.
    *(Size("v6e", H=4, G=1, D=128, C=256, R=rows, Q=requests, M=512, P=6400, running=LONG if requests == 32 or rows > 256 else MANY,
           prompts=(256, 2048, 256, 2048) if rows > 256 else (rows // 2, 1024, min(rows // 2, 128), 512), vector_memory=kernel.CALL_MEMORY)
      for rows, requests in (*((r, min(r, 256)) for r in (32, 64, 128, 256, 512, 1024, 2048)), *((r, 32) for r in (256, 512, 1024, 2048)))),
    # Qwen 3.6, cut over 8 chips: 2 of the 16 query heads, and the one of the two heads of keys and values that they read
    *(Size("v5e", H=2, G=1, D=256, C=128, R=rows, Q=32, M=64, P=pages, running=WIDE, prompts=prompts)
      for pages in (1536, 2048) for rows, prompts in ((32, (16, 1024, 16, 512)), (512, (256, 1024, 256, 512)))),
    # Qwen 3.6 with the attention whole on each of 8 chips: two calls, each with one key head and the 8 query heads that read it, from a pool of its own
    *(Size("v5e", H=8, G=1, D=256, C=128, R=rows, Q=32, M=64, P=1024, running=WIDE, prompts=prompts)
      for rows, prompts in ((32, (16, 1024, 16, 512)), (512, (128, 1024, 64, 512)))),
]

#: Gemma 3 27B, cut over 8 chips: 4 of the 32 query heads and the two of the 16 key heads that they read, in Coral's own order. Ten layers see the whole text, up to 131,072 tokens a request;
#: 52 see the last 1,024 positions, and a request lists only the pages that those stand on.
#: For v6e alone: the emitter picks a text by its types, which are the same for every chip. A call declares 16 MiB of fast memory, and the compiler gives it just that.
GEMMA_PAGES = (11_264, 1_408)  # in the pool of the whole text, and in the window's
GEMMA_PAGES_BESIDE_PICTURES = 6_144  # in the pool of the whole text for the target with pictures, whose chips also hold the encoder and a kept picture; the window's is the same
GEMMA = [
    Size("v6e", H=4, G=2, D=128, C=128, R=rows, Q=min(rows, 64), M=listed, P=pool, running=WIDE, prompts=(rows // 2, 1024, min(rows // 2, 256), 512), divisor=168, window=window,
         keys_before_values=True, vector_memory=kernel.CALL_MEMORY)
    for window, listed, pool in ((0, 1024, GEMMA_PAGES[0]), (0, 1024, GEMMA_PAGES_BESIDE_PICTURES), (1024, 32, GEMMA_PAGES[1])) for rows in (32, 64, 128, 256, 512, 1024)
]
#: The window's steps of answers read by blocks of 1,152 positions, as timed on one v6e chip.
GEMMA = [dataclasses.replace(s, running=(1, 1152, 1, 1152)) if s.window and s.R <= 64 else s for s in GEMMA]
#: Its steps with prompts, 128 to 1,024 rows, of both stores: the kernel also stores the step's keys and values. The whole text's, with blocks of 4,096, declares 17 MiB.
GEMMA_STORES = [dataclasses.replace(s, running=(1, one, 1, one), vector_memory=room << 20) for s in GEMMA if s.R >= 128 and s.P in GEMMA_PAGES for one, room in [(1152, 16) if s.window else (4096, 17)]]


#: The steps of Llama 3.1 8B on v6e with prompts and lists for 32 requests: the kernel also stores the step's keys and values. Longer blocks for the running requests: one v6e chip,
#: the pool's steps of 1,024 rows, 32 layers: 8.80 ms with 1-8192-1-8192 and 9.05 with 1-4096-1-4096.
STORES = [Size("v6e", H=4, G=1, D=128, C=256, R=rows, Q=32, M=512, P=6400, running=FORMULA, prompts=(256, 2048, 256, 2048), vector_memory=kernel.CALL_MEMORY)
          for rows in (512, 1024, 2048)]
#: The steps of Gemma 3 27B that hold a picture of 256 rows, 512 and 1,024 rows, over both pools of the target with pictures. They read by `attend_runs_read`. What is believed of these four texts
#: stands in `proofs/attention_grouped.rs` of the emitter; no check of the start takes a unit that calls one as read back.
GEMMA_PICTURES = [s for s in GEMMA if s.R in (512, 1024) and s.P in (GEMMA_PAGES_BESIDE_PICTURES, GEMMA_PAGES[1])]
PICTURE = (256, 1024, 256, 512)


def constants(s: Size) -> dict[str, fractions.Fraction]:
    # The scale is a root, so its square is what a fraction can say.
    found = {"score_scale_squared": fractions.Fraction(kernel.score_scale(s.divisor or s.D) ** 2).limit_denominator(1 << 20)}
    if s.keys_before_values:  # two heads: the shape of the pool does not say its order, so a caller has to ask for it
        found |= {"window": fractions.Fraction(s.window), "keys_before_values": fractions.Fraction(1)}
    return found


def kernels() -> list[Kernel]:
    found = []
    for s in GEMMA_PICTURES:
        told = functools.partial(kernel.attend_runs_read, pictures=PICTURE, **{n: w for n, w in s.told.items() if w})
        found.append(Kernel("attend_runs_read", f"attend_runs_read_{s.name}", s.generation, told, (*s.shapes(), jax.ShapeDtypeStruct((s.R,), "int32")), constants(s), served=True,
                            steps=functools.partial(steps_with_pictures, s, PICTURE)))
    for role, function, sizes in (("attend_paged_read", kernel.attend_paged_read, SIZES + GEMMA), ("attend_paged", kernel.attend_paged, STORES + GEMMA_STORES)):
        for s in sizes:
            told = functools.partial(function, **{n: w for n, w in s.told.items() if w})
            q, *rest = s.shapes()
            new = [jax.ShapeDtypeStruct((s.R, s.G, s.D), q.dtype)] * 2 if role == "attend_paged" else []
            returned = {3: 1} if new else {}
            found.append(Kernel(role, f"{role}_{s.name}", s.generation, told, (q, *new, *rest), constants(s), returned, served=True, steps=functools.partial(steps, s, stores=bool(new))))
    return found
