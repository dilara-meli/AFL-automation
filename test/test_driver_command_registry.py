"""Instance command discovery must follow effective methods and target rendering."""

from flask import Response

from AFL.automation.APIServer import APIServer
from AFL.automation.APIServer.Driver import Driver
from AFL.automation.vision.CameraHub import CameraHub


def test_effective_methods_have_independent_metadata():
    class First(Driver):
        @Driver.queued()
        def operation(self, first=1):
            return first

        @Driver.unqueued()
        def read_only(self):
            return {"first": True}

    class Second(First):
        @Driver.queued()
        def operation(self, second=2):
            return second

        # An undecorated override must not inherit an unqueued route.
        def read_only(self):
            return {"second": True}

    first, second = First("first"), Second("second")
    assert first.queued.function_info["operation"]["kwargs"] == [("first", 1)]
    assert second.queued.function_info["operation"]["kwargs"] == [("second", 2)]
    assert "read_only" in first.unqueued.functions
    assert "read_only" not in second.unqueued.functions
    assert "start" not in first.queued.functions


def test_unqueued_rendering_uses_selected_child_metadata():
    class Text(Driver):
        @Driver.unqueued(render_hint="html")
        def shared_read(self):
            return "<p>text camera</p>"

    class Binary(Driver):
        @Driver.unqueued(render_hint="response")
        def shared_read(self):
            return Response(b"video bytes", mimetype="video/mp4")

    hub = CameraHub([Text("text"), Binary("binary")])
    server = APIServer("CameraHub")
    server.add_standard_routes()
    server.create_queue(hub)
    client = server.app.test_client()
    text = client.get("/shared_read?device=text")
    assert text.status_code == 200 and text.mimetype == "text/html"
    assert b"text camera" in text.data
    binary = client.get("/shared_read?device=binary")
    assert binary.status_code == 200 and binary.mimetype == "video/mp4"
    assert binary.data == b"video bytes"
