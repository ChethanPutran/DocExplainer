import os
from typing import Optional
from ..base.exceptions import UnsupportedFileTypeError
from ..widgets.viewers import PDFViewer, TextViewer,  HTMLViewer, OfficeViewer, DocumentViewer
from ..models.signals import UISignals
from ..utils.url_download import source_of


class ViewerFactory:
    """Factory for creating document viewers"""
    
    _viewers = {
        '.pdf': PDFViewer,
        '.txt': TextViewer,
        '.text': TextViewer,
        '.md': TextViewer,
        '.markdown': TextViewer,
        '.html': HTMLViewer,
        '.htm': HTMLViewer,
        '.docx': OfficeViewer,
        '.pptx': OfficeViewer,
    }
    
    @classmethod
    def register_viewer(cls, extension: str, viewer_class):
        """Register a new viewer for an extension"""
        cls._viewers[extension.lower()] = viewer_class
    
    @classmethod
    def create_viewer(cls, path: str, signals: UISignals = None) -> DocumentViewer:
        """Create appropriate viewer for file"""
        ext = os.path.splitext(path)[1].lower()
        
        viewer_class = cls._viewers.get(ext)
        if viewer_class is HTMLViewer and source_of(path):          # a page from the web: as in a browser
            from ..widgets.viewers import web_viewer
            if web_viewer.available():
                return web_viewer.WebViewer(signals=signals)
            from ..utils import web_pack
            pack = web_pack.offered()                                # the program without Python: offer the web view
            if pack is not None:
                from ..widgets.common.web_pack_bar import WebPackBar
                viewer = viewer_class(signals=signals)
                viewer.layout().insertWidget(0, WebPackBar(pack, viewer))
                return viewer
        if viewer_class:
            return viewer_class(signals=signals)
        
        raise UnsupportedFileTypeError(f"No viewer available for {ext} files")
    
    @classmethod
    def get_supported_extensions(cls) -> list:
        """Get list of supported extensions"""
        return list(cls._viewers.keys())