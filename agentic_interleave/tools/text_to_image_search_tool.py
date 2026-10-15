import asyncio
import http.client
import json
import os

from agentic_interleave.tools.shared import (
    DeepResearchTool,
    log_tool_event,
    run_with_retries_async,
)
from agentic_interleave.tools.search_cache import (
    get_text_to_image_cache,
    set_text_to_image_cache,
)


class TextToImageSearchTool(DeepResearchTool):
    """Text-to-image search tool using Serper API to find relevant images for text queries."""

    def __init__(self):
        super().__init__(
            name="text_to_image_search",
            description="Search for images based on text queries. Use this to find visual representations, images, posters, logos, or other visual content related to entities, concepts, or subjects mentioned in your answer. Returns images from the knowledge graph and search results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The text query for which to find images (e.g., 'Ben-Hur 1959 movie poster', 'Apple Inc logo', 'Statue of Liberty').",
                    },
                },
                "required": ["query"],
            },
        )
        self.serper_api_key = (
            os.getenv("SERPER_API_KEY") or os.getenv("SERP_API_KEY")
        )
        self.serper_images_url = os.getenv(
            "IMAGE_SEARCH_URL", "https://google.serper.dev/images"
        )

    async def call(self, **kwargs) -> str:
        """
        Search for images using Serper API with caching support.

        Args:
            **kwargs: Should contain 'query' parameter with text query for image search

        Returns:
            String containing formatted image search results or error message
        """
        query = kwargs.get("query")
        if not query:
            return "[Image Search Error]: No query provided"

        # Try to get from cache first
        cached_result = get_text_to_image_cache(query)
        if cached_result:
            log_tool_event("TextToImageSearch", "cache_hit", {"query": query})
            formatted = self._format_image_results(cached_result, query, max_images=5)
            return formatted.get("summary", json.dumps(formatted, ensure_ascii=False))

        if not self.serper_api_key:
            return "[Image Search - API Key Required]\n\nSet SERPER_API_KEY (from serper.dev) to enable image search.\nProviding placeholder results..."

        log_tool_event("TextToImageSearch", "start", {"query": query})

        try:
            raw_result = await run_with_retries_async(
                lambda: self._do_serper_api_call(query),
                attempts=3,
            )

            # Save raw result to cache (with all images)
            await set_text_to_image_cache(query, raw_result)

            log_tool_event("TextToImageSearch", "success", {"query": query, "result_count": len(raw_result.get("images", []))})

            # Format for output (only top 5 images for model)
            formatted = self._format_image_results(raw_result, query, max_images=5)
            return formatted.get("summary", json.dumps(formatted, ensure_ascii=False))
        except Exception as e:
            error_msg = f"[Image Search Error]: {str(e)}"
            log_tool_event("TextToImageSearch", "error", {"query": query, "error": str(e)})
            return error_msg

    def _do_serper_api_call(self, query: str) -> dict:
        """
        Perform image search via Serper API using http.client. Returns raw response.

        Args:
            query: Image search query

        Returns:
            Raw dictionary containing image search results from Serper API
        """
        try:
            # Parse URL to get host and path
            url_parts = self.serper_images_url.replace("https://", "").split("/")
            host = url_parts[0]
            path = "/" + "/".join(url_parts[1:])

            # Create HTTPS connection
            conn = http.client.HTTPSConnection(host)

            payload = json.dumps({
                "q": query,
                "num": 10
            })

            headers = {
                'X-API-KEY': self.serper_api_key,
                'Content-Type': 'application/json'
            }

            # Send request
            conn.request("POST", path, payload, headers)
            res = conn.getresponse()
            data = res.read().decode("utf-8")
            conn.close()

            # Parse and return raw response
            return json.loads(data)

        except Exception as e:
            return {
                "error": str(e),
                "query": query,
                "images": []
            }

    def _format_image_results(self, api_response: dict, query: str, max_images: int = 5) -> dict:
        """
        Format Serper image API response for use in answers.

        Args:
            api_response: Raw response from Serper API
            query: Original query
            max_images: Maximum number of images to include in output

        Returns:
            Formatted dictionary with key image results
        """
        images = []

        # Extract from knowledge graph if available
        if "knowledgeGraph" in api_response:
            kg = api_response["knowledgeGraph"]
            if kg.get("imageUrl"):
                images.append({
                    "url": kg["imageUrl"],
                    "title": kg.get("title", query),
                    "source": "knowledgeGraph"
                })

        # Extract from image search results
        if "images" in api_response:
            for img in api_response["images"][:max_images]:
                images.append({
                    "url": img.get("imageUrl"),
                    "title": img.get("title", query),
                    "source": "imageSearch",
                    "link": img.get("link")
                })

        # Build formatted response
        formatted = {
            "query": query,
            "images": images,
            "totalImages": len(images),
            "knowledgeGraph": api_response.get("knowledgeGraph", {}),
            "raw_response": api_response
        }

        # Generate text summary with explicit idx mapping
        summary_lines = [f"Image search results for: '{query}'"]

        if images:
            summary_lines.append(f"\nFound {len(images)} relevant images:")
            for i, img in enumerate(images, 1):
                summary_lines.append(f"[idx={i}] {i}. {img['title']}")
                summary_lines.append(f"   URL: {img['url']}")
                if img.get('link'):
                    summary_lines.append(f"   Link: {img['link']}")
            summary_lines.append(f"\nTo embed images in your answer, use idx value from 1 to {len(images)} in the format: <image>{{\"query\": \"{query}\", \"idx\": NUMBER}}</image>")
        else:
            summary_lines.append("No images found.")

        formatted["summary"] = "\n".join(summary_lines)

        return formatted


# Async wrapper to maintain interface consistency
async def text_to_image_search(query: str) -> dict | str:
    """Async wrapper for text-to-image search."""
    tool = TextToImageSearchTool()
    return await tool(query)
