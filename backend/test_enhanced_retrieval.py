#!/usr/bin/env python3
"""
Test Enhanced Retrieval System

Test the new LLM-driven retrieval approach with target queries:
- "teenage bedroom ideas"
- "kids study room tips"
- "living room decor tips"
"""

import os
import sys
import json
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# Load environment
from env_loader import load_environment_vars

load_environment_vars()

from config import get_openai_key, validate_openai_key

# Verify API key
if not validate_openai_key():
    logger.error("OpenAI API key validation failed")
    exit(1)

OPENAI_API_KEY = get_openai_key()


def test_section_processing():
    """Test LLM section processing on a few sample blogs."""
    logger.info("Testing LLM Section Processing...")

    from rag.llm_section_processor import LLMSectionProcessor

    # Test with a few sample blogs
    blogs_dir = os.path.join(backend_root, "data", "cleaned_blogs")
    blog_files = [
        os.path.join(
            blogs_dir,
            "beautifulhomes_asianpaints_com_blogs_1bhk-interior-design-ideas.html.md",
        ),
        os.path.join(
            blogs_dir,
            "beautifulhomes_asianpaints_com_blogs_bedroom-decoration-ideas-tips.html.md",
        ),
        os.path.join(
            blogs_dir,
            "beautifulhomes_asianpaints_com_blogs_aesthetic-room-decor.html.md",
        ),
    ]

    # Filter to existing files
    existing_files = [f for f in blog_files if os.path.exists(f)]
    logger.info(f"Testing with {len(existing_files)} sample blog files")

    processor = LLMSectionProcessor(OPENAI_API_KEY)

    total_sections = 0
    for blog_file in existing_files:
        try:
            logger.info(f"Processing: {os.path.basename(blog_file)}")
            sections = processor.process_single_blog_file(blog_file)
            total_sections += len(sections)

            # Log first section for inspection
            if sections:
                first_section = sections[0]
                logger.info(
                    f"  First section: {first_section.metadata.get('section_title', 'No title')}"
                )
                logger.info(f"  Audience: {first_section.metadata.get('audience')}")
                logger.info(f"  Room: {first_section.metadata.get('room')}")
                logger.info(f"  Topic: {first_section.metadata.get('topic')}")
                logger.info(
                    f"  Navigation: {first_section.metadata.get('is_navigation_or_boilerplate')}"
                )

        except Exception as e:
            logger.error(f"Error processing {blog_file}: {e}")

    logger.info(f"Section processing test complete: {total_sections} sections created")
    return total_sections > 0


def test_query_analysis():
    """Test LLM query analysis on target queries."""
    logger.info("Testing LLM Query Analysis...")

    from rag.llm_query_analyzer import LLMQueryAnalyzer

    analyzer = LLMQueryAnalyzer(OPENAI_API_KEY)

    test_queries = [
        "teenage bedroom ideas",
        "kids study room tips",
        "living room decor tips",
        "small bedroom organization",
        "modern kitchen design",
    ]

    for query in test_queries:
        try:
            logger.info(f"Analyzing query: '{query}'")
            facets = analyzer.analyze_query(query)

            logger.info(f"  Audience: {facets.audience}")
            logger.info(f"  Room: {facets.room}")
            logger.info(f"  Topic verbs: {facets.topic_verbs}")
            logger.info(f"  Weights: {facets.facet_weights}")

        except Exception as e:
            logger.error(f"Error analyzing query '{query}': {e}")

    logger.info("Query analysis test complete")


def test_enhanced_index_build():
    """Test building enhanced index with limited files."""
    logger.info("Testing Enhanced Index Build (Test Mode)...")

    try:
        # Import and run enhanced index build in test mode
        import subprocess

        cmd = [
            sys.executable,
            os.path.join(backend_root, "build_enhanced_index.py"),
            "--test",
        ]

        logger.info("Running enhanced index build in test mode...")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=backend_root)

        if result.returncode == 0:
            logger.info("Enhanced index build successful!")
            logger.info(f"Output: {result.stdout}")
            return True
        else:
            logger.error(f"Enhanced index build failed: {result.stderr}")
            return False

    except Exception as e:
        logger.error(f"Error running enhanced index build: {e}")
        return False


def test_enhanced_retrieval():
    """Test enhanced retrieval on target queries."""
    logger.info("Testing Enhanced Retrieval...")

    try:
        from rag.enhanced_retriever_v2 import EnhancedRetrieverWrapper

        # Initialize wrapper
        wrapper = EnhancedRetrieverWrapper(OPENAI_API_KEY)

        if not wrapper.is_available():
            logger.warning("Enhanced retriever not available - index may not be built")
            return False

        # Test target queries
        test_queries = [
            "teenage bedroom ideas",
            "kids study room tips",
            "living room decor tips",
        ]

        for query in test_queries:
            logger.info(f"Testing query: '{query}'")

            # Test with quality gate
            result = wrapper.search_with_quality_gate(query, k=5)

            logger.info(f"  Quality gate passed: {result['quality_gate_passed']}")
            logger.info(f"  Top score: {result['top_score']:.3f}")
            logger.info(f"  Results count: {len(result['documents'])}")

            if result["suggestion"]:
                logger.info(f"  Suggestion: {result['suggestion']}")

            # Show top results
            for i, doc in enumerate(result["documents"][:3]):
                title = doc.metadata.get("title", "No title")
                audience = doc.metadata.get("audience", "unknown")
                room = doc.metadata.get("room", "unknown")
                logger.info(f"    {i+1}. {title} (audience: {audience}, room: {room})")

        logger.info("Enhanced retrieval test complete")
        return True

    except Exception as e:
        logger.error(f"Error testing enhanced retrieval: {e}")
        return False


def main():
    """Run all tests in sequence."""
    logger.info("Starting Enhanced Retrieval System Tests")
    logger.info("=" * 60)

    test_results = []

    # Test 1: Section Processing
    logger.info("\n1. Testing Section Processing")
    logger.info("-" * 30)
    test_results.append(("Section Processing", test_section_processing()))

    # Test 2: Query Analysis
    logger.info("\n2. Testing Query Analysis")
    logger.info("-" * 30)
    test_results.append(("Query Analysis", test_query_analysis()))

    # Test 3: Enhanced Index Build
    logger.info("\n3. Testing Enhanced Index Build")
    logger.info("-" * 30)
    test_results.append(("Enhanced Index Build", test_enhanced_index_build()))

    # Test 4: Enhanced Retrieval (only if index build succeeded)
    if test_results[-1][1]:  # If index build succeeded
        logger.info("\n4. Testing Enhanced Retrieval")
        logger.info("-" * 30)
        test_results.append(("Enhanced Retrieval", test_enhanced_retrieval()))
    else:
        logger.warning("Skipping retrieval test - index build failed")
        test_results.append(("Enhanced Retrieval", False))

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)

    all_passed = True
    for test_name, passed in test_results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        logger.info(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        logger.info("\n🎉 All tests passed! Enhanced retrieval system is ready.")
    else:
        logger.error("\n💥 Some tests failed. Please check the errors above.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
