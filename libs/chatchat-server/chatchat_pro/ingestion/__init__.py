"""Document parsing, normalization and chunking adapters."""

from chatchat_pro.ingestion.chunker import StructureAwareChunker
from chatchat_pro.ingestion.errors import ParserError
from chatchat_pro.ingestion.parsers import ParserRegistry

__all__ = ["ParserError", "ParserRegistry", "StructureAwareChunker"]
