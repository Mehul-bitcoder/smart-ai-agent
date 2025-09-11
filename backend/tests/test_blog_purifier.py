#!/usr/bin/env python3
"""
Test Blog Purifier on a Single Blog
Tests the blog purification system to ensure it's working correctly
"""

import json
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from blog_purifier import BlogPurifier


def test_single_blog():
    """Test the blog purifier on a single blog"""
    print("🧪 Testing Blog Purifier on Single Blog")
    print("=" * 50)

    # Initialize the purifier
    purifier = BlogPurifier()

    # Test with the sample blog content from the purifier
    test_content = """
    No Title Source URL: https://www.beautifulhomes.asianpaints.com/blogs/teenage-bedroom-theme-ideas.html Scraped on: 2025-08-12 16:30:53 Home Interior Design Blogs & Tips Teenage bedroom theme ideas
    
    Whether you're a teen excited to revamp your space or a parent looking for inspiration, you'll find themes that cater to all kinds of styles and personalities.
    
    Navigating the teenage years is all about self-discovery and expression, and what better way to reflect this journey than through creatively themed bedrooms?
    
    • Create a Lounge Zone
    A lounge zone is essential in any teenage bedroom, providing a place for relaxation and socialising. Incorporate comfortable seating options like bean bags, a small couch, or a plush rug with floor cushions.
    
    • Build an Alcove Bed
    An alcove bed not only maximises space but also adds a cosy retreat for your teen to unwind. This design creates a private nook and can be customised with storage options underneath.
    
    Teenage Guys Room Ideas
    • Try Dynamic Striped Walls
    • Go for a Tonal Grey Look
    • Add Vintage Style
    • Try a Nautical Theme
    • Add Retro Chic Touches
    • Paint Walls Dark Navy
    • Use Geometric Décor Pieces
    • Use a Cool-toned Palette
    • Decorate for a Sports Fan
    """

    print("📝 Original Content:")
    print("-" * 30)
    print(test_content[:200] + "..." if len(test_content) > 200 else test_content)
    print()

    # Clean the blog
    print("🧹 Cleaning blog content...")
    cleaned_blog = purifier.clean_blog_content(test_content, "teenage_bedroom_test")

    # Display results
    print("\n✅ Cleaning Results:")
    print("=" * 50)

    print(f"📊 Blog ID: {cleaned_blog['blog_id']}")
    print(f"🏷️ Clean Title: {cleaned_blog['clean_title']}")
    print(f"📝 Word Count: {cleaned_blog['word_count']}")
    print(f"⭐ Quality Score: {cleaned_blog['quality_score']}/10")
    print(f"🔧 Has Structured Content: {cleaned_blog['has_structured_content']}")

    print(f"\n📖 Clean Content:")
    print("-" * 30)
    content_preview = (
        cleaned_blog["clean_content"][:300] + "..."
        if len(cleaned_blog["clean_content"]) > 300
        else cleaned_blog["clean_content"]
    )
    print(content_preview)

    if cleaned_blog["sections"]:
        print(f"\n📋 Sections Found ({len(cleaned_blog['sections'])}):")
        print("-" * 30)
        for i, section in enumerate(
            cleaned_blog["sections"][:3], 1
        ):  # Show first 3 sections
            print(f"{i}. {section['title']}")
            section_preview = (
                section["content"][:100] + "..."
                if len(section["content"]) > 100
                else section["content"]
            )
            print(f"   Content: {section_preview}")

    if cleaned_blog["key_points"]:
        print(f"\n💡 Key Points Found ({len(cleaned_blog['key_points'])}):")
        print("-" * 30)
        for i, point in enumerate(
            cleaned_blog["key_points"][:5], 1
        ):  # Show first 5 key points
            print(f"{i}. {point}")

    print(f"\n⏰ Cleaning Timestamp: {cleaned_blog['cleaning_timestamp']}")

    # Save the cleaned blog for inspection
    output_file = "test_cleaned_blog.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(cleaned_blog, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Cleaned blog saved to: {output_file}")

    # Quality assessment
    print(f"\n📊 Quality Assessment:")
    print("=" * 50)

    if cleaned_blog["quality_score"] >= 7:
        print("🎉 HIGH QUALITY: This blog is well-structured and informative!")
    elif cleaned_blog["quality_score"] >= 4:
        print("✅ MEDIUM QUALITY: This blog has good content but could be improved.")
    else:
        print("⚠️ LOW QUALITY: This blog needs significant improvement.")

    print(f"\nQuality breakdown:")
    print(
        f"  - Title quality: {'✅' if cleaned_blog['clean_title'] and len(cleaned_blog['clean_title']) > 10 else '❌'}"
    )
    print(f"  - Content length: {'✅' if cleaned_blog['word_count'] > 200 else '❌'}")
    print(
        f"  - Structured content: {'✅' if cleaned_blog['has_structured_content'] else '❌'}"
    )
    print(f"  - Key points: {'✅' if cleaned_blog['key_points'] else '❌'}")

    return cleaned_blog


def test_with_real_blog_file():
    """Test with an actual blog file if available"""
    print("\n🔍 Testing with Real Blog File")
    print("=" * 50)

    # Look for blog files in common locations
    possible_locations = [
        "data/blogs",
        "data_source/blogs",
        "data_source/faiss_index",
        "blogs",
    ]

    blog_files = []
    for location in possible_locations:
        path = Path(location)
        if path.exists():
            # Look for markdown, text, or JSON files
            for ext in ["*.md", "*.txt", "*.json"]:
                blog_files.extend(path.rglob(ext))

    if not blog_files:
        print("❌ No blog files found in common locations")
        print("💡 Make sure you have blog files in one of these directories:")
        for loc in possible_locations:
            print(f"   - {loc}")
        return None

    print(f"📚 Found {len(blog_files)} potential blog files")

    # Test with the first blog file
    test_file = blog_files[0]
    print(f"🧪 Testing with: {test_file}")

    try:
        # Read the file
        with open(test_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Clean it
        purifier = BlogPurifier()
        blog_id = test_file.stem
        cleaned = purifier.clean_blog_content(content, blog_id)

        print(f"✅ Successfully cleaned blog: {blog_id}")
        print(f"📊 Quality score: {cleaned['quality_score']}/10")
        print(f"📝 Word count: {cleaned['word_count']}")

        # Save the cleaned version
        output_file = f"cleaned_{blog_id}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, indent=2, ensure_ascii=False)

        print(f"💾 Cleaned blog saved to: {output_file}")
        return cleaned

    except Exception as e:
        print(f"❌ Error testing with real blog file: {e}")
        return None


if __name__ == "__main__":
    print("🚀 Blog Purifier Test Suite")
    print("=" * 50)

    # Test 1: Sample blog
    print("\n" + "=" * 50)
    print("TEST 1: Sample Blog Content")
    print("=" * 50)
    test_single_blog()

    # Test 2: Real blog file (if available)
    print("\n" + "=" * 50)
    print("TEST 2: Real Blog File")
    print("=" * 50)
    test_with_real_blog_file()

    print("\n🎉 Blog Purifier Test Suite Completed!")
    print("💡 Check the generated JSON files to inspect the cleaning results.")
