import sys

from bench import measure
from movie import movie
from verify import gallery

mode = sys.argv[1]
assert mode in ("quick", "full", "final")
measure(full=mode == "full")
gallery("gpu")
movie("final" if mode == "final" else "preview")
movie("zoom")
