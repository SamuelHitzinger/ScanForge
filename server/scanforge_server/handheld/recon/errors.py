"""Outcomes of a reconstruction that are about the capture, not about the software."""


class NotReconstructable(ValueError):
    """The observations cannot give a trustworthy model of the chosen segment: too few views
    show it, the views do not connect, or they contradict each other. This is a normal result
    of a capture (the job keeps its dataset and says why there is no model). Anything else
    that goes wrong (a tool that crashes, a file that cannot be read) is a failure and must not
    be reported this way."""
