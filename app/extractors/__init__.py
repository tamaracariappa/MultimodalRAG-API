"""Format extractors (PLAN.md §5.2): two plain registries keyed by file_type, no plugin framework.

EXTRACT[file_type](path, filename, settings) -> Extraction
RENDER[file_type](path, figure_locator) -> image bytes (vision summaries read figures through it)
"""

from app.extractors import docx, image, pdf, pptx, xlsx

EXTRACT = {"pdf": pdf.extract, "image": image.extract, "pptx": pptx.extract, "xlsx": xlsx.extract, "docx": docx.extract}
RENDER = {
    "pdf": pdf.render_figure,
    "image": image.render_figure,
    "pptx": pptx.render_figure,
    "xlsx": xlsx.render_figure,
    "docx": docx.render_figure,
}
