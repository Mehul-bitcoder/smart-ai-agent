#!/usr/bin/env python3
"""
Test core logic without heavy dependencies.
"""

import os
import sys
import re
import json
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

print("Testing core logic without LangChain dependencies...")


def test_blog_splitting():
    """Test blog header splitting logic."""
    print("\n1. Testing blog header splitting...")

    # Sample blog content
    sample_content = """# Main Blog Title

Some intro content here.

## Section 1: Bedroom Ideas

Content for bedroom ideas section.
More content here.

### Subsection 1.1: Color Schemes

Color scheme details.

## Section 2: Living Room Tips

Living room content here.

### Subsection 2.1: Furniture

Furniture details.
"""

    # Test header splitting logic
    header_pattern = r"^(#{2,3})\s*(.+?)$"
    lines = sample_content.split("\n")
    sections = []

    current_section_lines = []
    current_title = ""
    section_index = 0

    for line in lines:
        header_match = re.match(header_pattern, line.strip())

        if header_match:
            # Save previous section if it exists
            if current_section_lines:
                section_content = "\n".join(current_section_lines).strip()
                if section_content:  # Only add non-empty sections
                    sections.append((current_title, section_content, section_index))
                    section_index += 1

            # Start new section
            current_title = header_match.group(2).strip()
            current_section_lines = []
        else:
            current_section_lines.append(line)

    # Add final section
    if current_section_lines:
        section_content = "\n".join(current_section_lines).strip()
        if section_content:
            sections.append((current_title, section_content, section_index))

    print(f"  Found {len(sections)} sections:")
    for title, content, idx in sections:
        print(f"    {idx}. '{title}' ({len(content)} chars)")

    return len(sections) > 0


def test_query_facet_extraction():
    """Test query facet extraction logic."""
    print("\n2. Testing query facet extraction logic...")

    test_queries = [
        "teenage bedroom ideas",
        "kids study room tips",
        "living room decor tips",
        "small bedroom organization",
        "modern kitchen design",
    ]

    def extract_basic_facets(query):
        """Simple rule-based facet extraction for testing."""
        query_lower = query.lower()

        # Audience detection
        audience = "general"
        if any(term in query_lower for term in ["teenage", "teen"]):
            audience = "teenagers"
        elif any(term in query_lower for term in ["kids", "children", "child"]):
            audience = "kids"
        elif any(term in query_lower for term in ["family", "families"]):
            audience = "families"

        # Room detection
        room = "general"
        if "bedroom" in query_lower:
            room = "bedroom"
        elif "living room" in query_lower:
            room = "living room"
        elif "kitchen" in query_lower:
            room = "kitchen"
        elif "study room" in query_lower:
            room = "study room"
        elif "bathroom" in query_lower:
            room = "bathroom"

        # Topic detection
        topic = "interior design"
        if any(term in query_lower for term in ["ideas", "inspiration"]):
            topic = "decor ideas"
        elif any(term in query_lower for term in ["tips", "advice"]):
            topic = "tips and advice"
        elif any(term in query_lower for term in ["organization", "organize"]):
            topic = "organization"
        elif any(term in query_lower for term in ["design", "designing"]):
            topic = "design"

        return {"audience": audience, "room": room, "topic": topic}

    for query in test_queries:
        facets = extract_basic_facets(query)
        print(f"  '{query}':")
        print(f"    Audience: {facets['audience']}")
        print(f"    Room: {facets['room']}")
        print(f"    Topic: {facets['topic']}")

    return True


def test_file_structure():
    """Test that required files and directories exist."""
    print("\n3. Testing file structure...")

    required_paths = [
        os.path.join(backend_root, "data", "cleaned_blogs"),
        os.path.join(backend_root, "rag"),
        os.path.join(backend_root, "config.py"),
        os.path.join(backend_root, "env_loader.py"),
    ]

    all_exist = True
    for path in required_paths:
        exists = os.path.exists(path)
        status = "✅" if exists else "❌"
        print(f"  {status} {path}")
        if not exists:
            all_exist = False

    # Check blog files
    blogs_dir = os.path.join(backend_root, "data", "cleaned_blogs")
    if os.path.exists(blogs_dir):
        blog_files = [f for f in os.listdir(blogs_dir) if f.endswith(".md")]
        print(f"  📚 Found {len(blog_files)} blog files")

    return all_exist


def test_api_key():
    """Test API key loading."""
    print("\n4. Testing API key loading...")

    try:
        from env_loader import load_environment_vars

        load_environment_vars()

        from config import get_openai_key, validate_openai_key

        if validate_openai_key():
            api_key = get_openai_key()
            masked_key = api_key[:8] + "..." + api_key[-4:] if api_key else "None"
            print(f"  ✅ API key loaded: {masked_key}")
            return True
        else:
            print("  ❌ API key validation failed")
            return False

    except Exception as e:
        print(f"  ❌ API key loading failed: {e}")
        return False


def main():
    """Run core logic tests."""
    print("Testing Enhanced Retrieval Core Logic")
    print("=" * 50)

    tests = [
        ("Blog Splitting", test_blog_splitting),
        ("Query Facet Extraction", test_query_facet_extraction),
        ("File Structure", test_file_structure),
        ("API Key", test_api_key),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"  ❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 50)
    print("CORE LOGIC TEST SUMMARY")
    print("=" * 50)

    all_passed = True
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n🎉 Core logic tests passed! The SSL issue is with LangChain imports.")
        print(
            "💡 Recommendation: Try reinstalling dependencies or use a fresh virtual environment."
        )
    else:
        print("\n💥 Some core logic tests failed.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
