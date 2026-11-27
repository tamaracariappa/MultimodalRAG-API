"""Format extractors (PLAN.md §5.2): two plain registries keyed by file_type, no plugin framework.

EXTRACT[file_type](path, filename, settings) -> Extraction
RENDER[file_type](path, figure_locator) -> image bytes
"""

from app.extractors import image, pdf

EXTRACT = {"pdf": pdf.extract, "image": image.extract}
RENDER = {"pdf": pdf.render_figure, "image": image.render_figure}
