"""onnxruntime session options shared by every model of the app.

By default each session's CPU thread pool keeps spinning (busy-waiting) for a while after every
run, ready for the next one. One model alone gets a little faster from that, but the app runs
many sessions at once (face detector, swapper, masks, the AI voice…): their spinning threads
take whole cores from the ones that have work. With the face swap running, the AI voice's
synthesizer got ~6x slower and could not keep up with real time (choppy voice in calls).
Spinning off: threads sleep when idle and the cores go to the work.
"""

from __future__ import annotations

from typing import Any

SPIN_KEYS = ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning")


def session_options() -> Any:
    """A new `onnxruntime.SessionOptions`: quiet logs, no spinning thread pools."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    for key in SPIN_KEYS:
        options.add_session_config_entry(key, "0")
    return options
