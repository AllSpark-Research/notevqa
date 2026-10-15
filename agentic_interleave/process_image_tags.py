#!/usr/bin/env python3
"""
Post-process answer text to replace <image>keyword</image> tags with actual image URLs.

This script:
1. Parses the answer text
2. Extracts <image>keyword</image> tags
3. Looks up cached image search results by MD5(keyword)
4. Replaces tags with ![keyword](first_image_url) markdown format
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Optional


def md5_hash(text: str) -> str:
    """Compute MD5 hash of text, matching cache key generation."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def get_image_url_from_cache(keyword: str, cache_dir: str) -> Optional[str]:
    """
    Retrieve the first image URL from cached text-to-image search results.

    Args:
        keyword: The search keyword (must match what was used in text_to_image_search)
        cache_dir: Path to search cache directory

    Returns:
        First image URL from cache, or None if not found
    """
    cache_dir = Path(cache_dir)
    key = md5_hash(keyword)
    cache_file = cache_dir / "text_to_image_search_cache" / f"{key}.json"

    if not cache_file.exists():
        print(f"⚠️  Cache miss for '{keyword}' (hash: {key})")
        return None

    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Get raw response from cache
        raw_response = data.get('raw', {})

        # Try to get image from knowledge graph first
        if 'knowledgeGraph' in raw_response:
            kg = raw_response['knowledgeGraph']
            if kg.get('imageUrl'):
                return kg['imageUrl']

        # Fall back to first image from search results
        images = raw_response.get('images', [])
        if images and len(images) > 0:
            url = images[0].get('imageUrl')
            if url:
                return url

        print(f"⚠️  No image URL found in cache for '{keyword}'")
        return None

    except Exception as e:
        print(f"❌ Error reading cache for '{keyword}': {e}")
        return None


def process_image_tags(answer_text: str, cache_dir: str) -> str:
    """
    Replace <image>keyword</image> tags with actual image markdown.

    Args:
        answer_text: The answer text containing <image>keyword</image> tags
        cache_dir: Path to search cache directory

    Returns:
        Processed text with tags replaced by markdown image syntax
    """
    # Pattern to match <image>keyword</image>
    pattern = r'<image>(.*?)</image>'

    def replace_tag(match):
        keyword = match.group(1).strip()
        url = get_image_url_from_cache(keyword, cache_dir)

        if url:
            # Replace with markdown image format: ![keyword](url)
            return f"![{keyword}]({url})"
        else:
            # Keep original tag if image not found
            return match.group(0)

    # Replace all image tags
    processed = re.sub(pattern, replace_tag, answer_text)
    return processed


def main():
    """Example usage: process a single answer."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python process_image_tags.py <answer_text> [cache_dir]")
        print("\nExample:")
        print('  python process_image_tags.py "Ben-Hur was released in 1959. <image>Ben-Hur 1959</image>" /path/to/cache')
        sys.exit(1)

    answer_text = sys.argv[1]
    cache_dir = sys.argv[2] if len(sys.argv) > 2 else "./cache"

    print("Original answer:")
    print(answer_text)
    print("\n" + "="*80 + "\n")

    processed = process_image_tags(answer_text, cache_dir)

    print("Processed answer:")
    print(processed)


if __name__ == "__main__":
    main()
