"""The conventional pipeline. Imports nothing heavy until a photo is analysed."""


def ready() -> bool:
    """True when the trained weights and the packages they need are on this machine."""
    from vision import pipeline
    return pipeline.ready()


def predict(path):
    """Analyse one photo. Returns a MealResult with pipeline="conventional"."""
    from vision import pipeline
    return pipeline.predict(path)
