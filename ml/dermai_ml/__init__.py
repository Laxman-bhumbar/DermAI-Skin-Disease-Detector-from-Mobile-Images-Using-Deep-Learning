"""DermAI ML package.

Modules that need only OpenCV/NumPy (preprocessing, quality, segmentation, risk) are importable
without PyTorch, so the API can still run quality checks and lesion localisation on machines
where no model has been trained yet.
"""
__version__ = "1.0.0"
