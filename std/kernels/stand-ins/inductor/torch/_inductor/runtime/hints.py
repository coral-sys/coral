"""Import stub: the hint types Inductor's decorator arguments name (evaluated, never used by the build)."""
import enum
import collections


class ReductionHint(enum.Enum):
    INNER = 0
    OUTER = 1
    OUTER_TINY = 2
    DEFAULT = 3


class TileHint(enum.Enum):
    SQUARE = 0
    DEFAULT = 1


class AutotuneHint(enum.Enum):
    ONE_ELEMENT_PER_THREAD = 0


DeviceProperties = collections.namedtuple('DeviceProperties', ['type', 'index', 'multi_processor_count', 'cc',
    'major', 'regs_per_multiprocessor', 'max_threads_per_multi_processor', 'max_threads_per_block', 'warp_size'],
    defaults=[None] * 9)
