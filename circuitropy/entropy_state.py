def clear_saved_entropy(self) -> None:
    tempdir = getattr(self, "_entropy_tempdir", None)
    if tempdir is not None:
        tempdir.cleanup()
    self._entropy_tempdir = None
    self._entropy_partials = None
