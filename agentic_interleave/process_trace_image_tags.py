#!/usr/bin/env python3
"""
Process trace JSON files to replace <image> tags in predictions with actual image URLs.

Usage:
    python process_trace_image_tags.py <trace_json_file> [cache_dir] [output_file]

Example:
    python process_trace_image_tags.py doubao_mmsummary_test_output/doubao_mmsummary_test_trace.json
"""

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Optional


def md5_hash(text: str) -> str:
    """Compute MD5 hash of text, matching cache key generation."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def get_image_url_from_cache(query: str, idx: int, cache_dir: str) -> Optional[str]:
    """
    Retrieve image URL from cached text-to-image search results.

    Args:
        query: Search query string
        idx: Image index (1-based, where 1 is the first image)
        cache_dir: Cache directory path

    Returns:
        Image URL or None if not found
    """
    cache_dir = Path(cache_dir)
    key = md5_hash(query)
    cache_file = cache_dir / "text_to_image_search_cache" / f"{key}.json"

    if not cache_file.exists():
        return None

    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        raw_response = data.get('raw', {})

        # Try knowledge graph first (only for idx=1)
        if idx == 1 and 'knowledgeGraph' in raw_response:
            kg = raw_response['knowledgeGraph']
            if kg.get('imageUrl'):
                return kg['imageUrl']

        # Get from search results (idx is 1-based, array is 0-based)
        images = raw_response.get('images', [])
        if idx >= 1 and idx <= len(images):
            url = images[idx - 1].get('imageUrl')
            if url:
                return url

        return None

    except Exception:
        return None


def process_image_tags(text: str, cache_dir: str) -> tuple[str, dict]:
    """
    Replace <image>{"query": "...", "idx": ...}</image> tags with markdown image syntax.

    Returns:
        (processed_text, stats) where stats contains hit/miss counts
    """
    pattern = r'<image>(.*?)</image>'
    stats = {"hits": 0, "misses": 0, "images": []}

    def replace_tag(match):
        content = match.group(1).strip()

        try:
            # Parse JSON content
            tag_data = json.loads(content)
            query = tag_data.get("query", "")
            idx = tag_data.get("idx", 1)

            if not query:
                stats["misses"] += 1
                stats["images"].append({"query": query, "idx": idx, "status": "invalid"})
                return match.group(0)

            url = get_image_url_from_cache(query, idx, cache_dir)

            if url:
                stats["hits"] += 1
                stats["images"].append({
                    "query": query,
                    "idx": idx,
                    "status": "hit",
                    "url": url
                })
                return f"![{query}]({url})"
            else:
                stats["misses"] += 1
                stats["images"].append({
                    "query": query,
                    "idx": idx,
                    "status": "miss"
                })
                return match.group(0)  # Keep original tag

        except (json.JSONDecodeError, TypeError):
            # If not valid JSON, return as-is
            stats["misses"] += 1
            stats["images"].append({"content": content, "status": "parse_error"})
            return match.group(0)

    processed = re.sub(pattern, replace_tag, text)
    return processed, stats


def process_trace_file(trace_file: str, cache_dir: str, output_file: Optional[str] = None) -> dict:
    """
    Process a trace JSON file, replacing image tags in predictions.

    Args:
        trace_file: Path to trace JSON file
        cache_dir: Path to search cache directory
        output_file: Optional output file path (if None, overwrites input)

    Returns:
        Processing statistics
    """
    trace_file = Path(trace_file)
    cache_dir = Path(cache_dir)

    if not trace_file.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_file}")

    if not cache_dir.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    # Load trace JSON
    with open(trace_file, 'r', encoding='utf-8') as f:
        trace_data = json.load(f)

    # Process all trace fields
    stats = {
        "file": str(trace_file),
        "cache_dir": str(cache_dir),
        "trace_fields": {}
    }

    for trace_field, field_data in trace_data.items():
        if not isinstance(field_data, dict):
            continue

        prediction = field_data.get('prediction', '')
        if not prediction:
            continue

        processed, field_stats = process_image_tags(prediction, cache_dir)

        if processed != prediction:
            trace_data[trace_field]['prediction'] = processed
            stats["trace_fields"][trace_field] = field_stats
            print(f"\n✅ Processed trace field: {trace_field}")
            print(f"   Hits: {field_stats['hits']}, Misses: {field_stats['misses']}")
            for item in field_stats['images']:
                if item['status'] == 'hit':
                    print(f"   ✓ {item['query']} (idx={item['idx']})")
                elif item['status'] == 'miss':
                    print(f"   ✗ {item['query']} (idx={item['idx']}) - not in cache")
                else:
                    print(f"   ✗ {item.get('content', 'unknown')} - {item['status']}")
        else:
            print(f"\n⏭️  No image tags found in: {trace_field}")

    # Write output
    output_path = Path(output_file) if output_file else trace_file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(trace_data, f, ensure_ascii=False, indent=2)

    stats["output_file"] = str(output_path)
    return stats


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python process_trace_image_tags.py <trace_json_file> [cache_dir] [output_file]")
        print("\nExample:")
        print("  python process_trace_image_tags.py doubao_mmsummary_test_output/doubao_mmsummary_test_trace.json")
        sys.exit(1)

    trace_file = sys.argv[1]
    cache_dir = sys.argv[2] if len(sys.argv) > 2 else "./cache"
    output_file = sys.argv[3] if len(sys.argv) > 3 else None

    print("="*80)
    print("🖼️  Processing image tags in trace file...")
    print("="*80)

    try:
        stats = process_trace_file(trace_file, cache_dir, output_file)

        print("\n" + "="*80)
        print("✅ Processing complete!")
        print("="*80)
        print(f"Output file: {stats['output_file']}")
        print(f"Processed trace fields: {len(stats['trace_fields'])}")

        for field, field_stats in stats['trace_fields'].items():
            print(f"\n{field}:")
            print(f"  Hits: {field_stats['hits']}, Misses: {field_stats['misses']}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
