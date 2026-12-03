"""Verify a planner's target detection before it may stop: JEV-27B-VL judges whether the frame is clear enough,
SAM3 decides (selector ``jev_sam3``).

See ``perception.client.Verifier``; ``python -m perception`` runs it on one frame, ``python -m perception.server``
serves it over HTTP.
"""
__all__ = ["HOUSEHOLD", "Verdict", "Verifier", "ViewsVerdict"]


def __getattr__(name):
    if name in __all__:
        from perception import client
        return getattr(client, name)
    raise AttributeError(name)
