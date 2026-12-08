"""Verifier: JEV-27B-VL judges whether a detection is clear enough, SAM3 decides whether it is the target."""
__all__ = ["HOUSEHOLD", "Verdict", "Verifier"]


def __getattr__(name):
    if name in __all__:
        from perception import client
        return getattr(client, name)
    raise AttributeError(name)
