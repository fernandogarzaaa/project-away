"""v0.1.36: the app says who has the camera BEFORE it acknowledges the hand-over.

Main CI on Windows failed (test_app_hands_over_cameras_while_still_probing): the borrower saw the cameras
acknowledged as free while the ``camera.handover`` event (tray text, Agent Link "camera in use by") was not
published yet. Both hand-over paths now publish first, then acknowledge.
"""

from __future__ import annotations

import threading
from typing import Any

from away.app.camera_loop import CameraLoop


class _OrderShare:
    """A camera share that records the order of calls and ends the borrow right after the acknowledgement."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.acked = False

    def requested(self) -> bool:
        return not self.acked

    def requester(self) -> str:
        return "calibrate"

    def clear_owner(self) -> None:
        self.log.append("clear_owner")

    def ack_released(self, cameras: Any) -> None:
        self.log.append("ack")
        self.acked = True

    def clear_released(self) -> None:
        self.log.append("clear_released")


def test_camera_loop_publishes_who_has_the_camera_before_acknowledging() -> None:
    log: list[str] = []
    share = _OrderShare(log)
    loop = CameraLoop(
        lambda: iter(()),
        lambda n, t, f: None,
        threading.Event(),
        cameras=[0, 1],
        share=share,  # type: ignore[arg-type]
        publish=lambda t, d: log.append(f"publish:{t}:{d['released']}"),
        check_s=0.0,
    )
    loop._hand_over()
    assert log.index("publish:camera.handover:True") < log.index("ack")
    assert log[-1] == "publish:camera.handover:False"


def test_app_publishes_who_has_the_camera_before_acknowledging(monkeypatch: Any) -> None:
    from away.app.runner import AwayApp

    log: list[str] = []
    share = _OrderShare(log)

    class _Bus:
        def publish(self, topic: str, data: dict[str, Any]) -> None:
            log.append(f"publish:{topic}:{data['released']}")

    app = AwayApp.__new__(AwayApp)
    app.camera_share = share  # type: ignore[attr-defined]
    app.bus = _Bus()  # type: ignore[assignment]
    app.stop_event = threading.Event()
    app.camera_in_use_by = None
    monkeypatch.setattr(AwayApp, "_wait_devices_free", lambda self, timeout=5.0: True)
    app._wait_handover([0, 1])
    assert log.index("publish:camera.handover:True") < log.index("ack")
    assert log[-1] == "publish:camera.handover:False"
    assert app.camera_in_use_by is None
