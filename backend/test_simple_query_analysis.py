#!/usr/bin/env python3
"""
Simple test for query analysis without heavy dependencies.
"""

import os
import sys
from pathlib import Path

# Add backend to path
backend_root = Path(__file__).resolve().parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# Load environment
from env_loader import load_environment_vars

load_environment_vars()

from config import get_openai_key

OPENAI_API_KEY = get_openai_key()
print(f"API Key loaded: {'✅' if OPENAI_API_KEY else '❌'}")

# Test simple imports
try:
    from rag.llm_query_analyzer import LLMQueryAnalyzer

    print("✅ LLMQueryAnalyzer import successful")

    # Test query analysis
    analyzer = LLMQueryAnalyzer(OPENAI_API_KEY)
    print("✅ LLMQueryAnalyzer initialized")

    # Test a simple query
    facets = analyzer.analyze_query("teenage bedroom ideas")
    print("✅ Query analysis successful")
    print(f"  Audience: {facets.audience}")
    print(f"  Room: {facets.room}")
    print(f"  Topic: {facets.topic_verbs}")
    print(f"  Weights: {facets.facet_weights}")

except Exception as e:
    print(f"❌ Query analysis test failed: {e}")
    import traceback

    traceback.print_exc()
