class InsufficientReciprocalAnchorsError(RuntimeError):
    """Raised only when reciprocal anchors fail the pre-mapping minimum."""

    def __init__(self, *, stage, observed_n, required_n, diagnostics):
        self.stage = str(stage)
        self.observed_n = int(observed_n)
        self.required_n = int(required_n)
        self.diagnostics = dict(diagnostics)
        super().__init__(
            f"Insufficient reciprocal anchors at {self.stage}: "
            f"observed={self.observed_n}, required={self.required_n}"
        )
