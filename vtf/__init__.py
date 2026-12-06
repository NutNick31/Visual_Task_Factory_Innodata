"""Visual Task Factory: verified synthetic visual tasks for testing multimodal models.

    from vtf import test_model
    print(test_model("openai:gpt-6-luna", suite="quick"))
"""

__version__ = "0.2.0"
__all__ = ["test_model", "make_model", "TestResult", "__version__"]


def __getattr__(name):  # lazy, so `vtf --version` does not load matplotlib
    if name in ("test_model", "TestResult"):
        from vtf import suites

        return getattr(suites, name)
    if name == "make_model":
        from vtf.models.base import make_model

        return make_model
    raise AttributeError(name)
