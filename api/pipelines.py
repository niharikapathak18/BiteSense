"""The three pipelines behind one function.

The conventional pipeline appears in the app by itself once the repo has a `vision` package with
    vision.ready() -> bool            # weights are on this machine
    vision.predict(path) -> MealResult
"""
import importlib
import importlib.util
from functools import lru_cache

from nutrition import hybrid, vlm


class NotReady(RuntimeError):
    """This pipeline cannot run on this server."""


@lru_cache(maxsize=1)
def _model():
    return vlm.VLM()


def _vision():
    if importlib.util.find_spec("vision") is None:
        return None
    vision = importlib.import_module("vision")
    return vision if hasattr(vision, "predict") and hasattr(vision, "ready") and vision.ready() else None


def available() -> dict[str, bool]:
    try:
        model = bool(_model().api_key)
    except vlm.VLMError:
        model = False
    return {"hybrid": model, "vlm": model, "conventional": _vision() is not None}


def run(name: str, path):
    if name == "conventional":
        vision = _vision()
        if vision is None:
            raise NotReady("Our own trained model is not on this server yet. Choose another method.")
        return vision.predict(path)
    if not available()[name]:
        raise NotReady("This server has no AI model set up. Add the key to .env and restart it.")
    return {"hybrid": hybrid, "vlm": vlm}[name].analyze(path, _model())


def language_model():
    """The model that rewords advice, or None."""
    return _model() if available()["vlm"] else None
