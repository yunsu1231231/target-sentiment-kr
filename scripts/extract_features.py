"""train/dev/test 특징 추출 (1회, 캐시)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from newsent.data import ROOT, get_splits  # noqa: E402
from newsent.features import cached_features  # noqa: E402

for name, df in get_splits().items():
    f = cached_features(name, df["SRC"], df["ASPECT"], ROOT / ".cache" / "features",
                        log=lambda m, n=name: print(n, m, flush=True))
    print(name, "done", f["cls"].shape, "target_found=%.4f" % f["found"].mean(), flush=True)
