from agentic_interleave.tools.image_search_tool import ImageSearchTool
from agentic_interleave.tools.search_tool import SearchTool
from agentic_interleave.tools.shared import DeepResearchTool
from agentic_interleave.tools.visit_tool import VisitTool
from agentic_interleave.tools.text_to_image_search_tool import TextToImageSearchTool


def get_all_tools(search_engine: str = "google") -> dict[str, DeepResearchTool]:
    return {
        "search": SearchTool(search_engine=search_engine),
        "image_search": ImageSearchTool(),
        "text_to_image_search": TextToImageSearchTool(),
        "visit": VisitTool(),
    }


def get_tool(name: str) -> DeepResearchTool:
    return get_all_tools().get(name)


__all__ = [
    "DeepResearchTool",
    "SearchTool",
    "ImageSearchTool",
    "TextToImageSearchTool",
    "VisitTool",
    "get_tool",
    "get_all_tools",
]
