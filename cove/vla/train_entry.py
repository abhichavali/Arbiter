"""``lerobot-train`` with one environment fix: PyAV/dav1d video decoding limited to ``COVE_AV_THREADS`` threads.

On box 1 the default dav1d decoder opens one thread per core (128) per decoder; with 8 DataLoader workers x 2 cameras
next to the Isaac processes this hits the container's pids limit (pids.max 4352) and avcodec_open2 fails with ENOMEM.
torchcodec needs system FFmpeg libraries, which are not installed. Training math is unchanged."""
from __future__ import annotations

import os
import sys


def _patch() -> None:
    import av

    from lerobot.datasets import video_utils

    n = int(os.environ.get("COVE_AV_THREADS", "2"))

    class _AV:
        def __getattr__(self, k):
            return getattr(av, k)

        @staticmethod
        def open(*a, **kw):
            c = av.open(*a, **kw)
            try:
                if getattr(c, "streams", None) is not None and c.streams.video:
                    c.streams.video[0].codec_context.thread_count = n
            except Exception:  # noqa: BLE001 - write containers etc.
                pass
            return c

    video_utils.av = _AV()


if __name__ == "__main__":
    _patch()
    from lerobot.scripts.lerobot_train import main

    sys.argv[0] = "lerobot-train"
    sys.exit(main())
