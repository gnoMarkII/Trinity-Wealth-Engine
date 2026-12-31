"""The way back from a part to the wiring."""
from types import ModuleType


def wiring() -> ModuleType:
    """``api.dependencies`` as it is at this moment; imported here because it imports the parts itself."""
    from api import dependencies

    return dependencies
