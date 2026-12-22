"""Instance command discovery must follow effective methods."""

from AFL.automation.APIServer.Driver import Driver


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
