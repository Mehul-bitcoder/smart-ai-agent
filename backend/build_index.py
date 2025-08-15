#!/usr/bin/env python3
"""
Enhanced Unified FAISS Index Builder

This script builds a unified FAISS index from both Excel product files and blog content
with dynamic domain classification for the smart AI agent.
"""

import os
import pandas as pd
from glob import glob
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
from dotenv import load_dotenv
import json
import markdown
from bs4 import BeautifulSoup
from pathlib import Path
import logging
import time
from datetime import datetime

# Import our dynamic domain classifier and smart incremental indexer
from rag.domain_classifier import DynamicDomainClassifier
from rag.smart_incremental_indexer import SmartIncrementalIndexer

# Load environment variables from .env file
load_dotenv(".env", override=True)  # override=True ensures .env takes precedence

# Import config after loading environment variables
from config import get_openai_key, validate_openai_key

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Verify API key is loaded
if not validate_openai_key():
    exit(1)
else:
    print("OpenAI API key loaded successfully")
    OPENAI_API_KEY = get_openai_key()

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BLOGS_DIR = os.path.join(DATA_DIR, "blogs")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "data_source", "faiss_index")
os.makedirs(INDEX_DIR, exist_ok=True)

# Batch processing constants to avoid token limits
BATCH_SIZE = 100  # Process documents in smaller batches
EMBEDDING_BATCH_SIZE = 100  # Reduced batch size to avoid token limits


def get_all_excel_files(data_dir):
    """Get all Excel files, excluding temporary lock files"""
    all_files = glob(os.path.join(data_dir, "**", "*.xlsx"), recursive=True)
    # Filter out temporary Excel lock files (files starting with ~$)
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("~$")]
    return valid_files


def get_all_blog_files(blogs_dir):
    """Get all blog markdown files"""
    if not os.path.exists(blogs_dir):
        logger.warning(f"⚠️ Blogs directory not found: {blogs_dir}")
        return []

    blog_files = glob(os.path.join(blogs_dir, "**", "*.md"), recursive=True)
    logger.info(f"📚 Found {len(blog_files)} blog files")
    return blog_files


def generate_product_type_mappings(df):
    """
    Generate product type mappings from sub_category to main_category.
    """
    print("🔍 Generating sub_category → main_category mappings...")
    mappings = {}
    if "sub_category" in df.columns and "main_category" in df.columns:
        pairs = df[["sub_category", "main_category"]].dropna().drop_duplicates()
        for _, row in pairs.iterrows():
            sub = str(row["sub_category"]).strip().lower()
            main = str(row["main_category"]).strip().lower()
            mappings[sub] = main
            print(f"  📝 {sub} → {main}")
    print(f"✅ Generated {len(mappings)} sub_category → main_category mappings")
    return mappings


def process_blog_content(
    blog_file: str, domain_classifier: DynamicDomainClassifier
) -> Document:
    """
    Process a single blog file and return a Document object with ENHANCED metadata.

    Args:
        blog_file: Path to the blog markdown file
        domain_classifier: Domain classifier instance

    Returns:
        Document object with enhanced blog content and metadata (25 fields)
    """
    try:
        with open(blog_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Extract filename and title
        filename = os.path.basename(blog_file)
        title = filename.replace(".md", "").replace("_", " ").title()

        # Clean markdown content
        clean_content = clean_blog_content(content)

        # Use enhanced content indexer for rich metadata
        from rag.enhanced_content_indexer import EnhancedContentIndexer, ContentItem

        # Create content item
        content_item = ContentItem(
            id=filename,
            title=title,
            content=clean_content,
            url=f"/blog/{filename}",
            author="Beautiful Homes Asian Paints",
            category="Blog",
            tags=["blog", "interior design", "home decor"],
        )

        # Initialize enhanced indexer
        enhanced_indexer = EnhancedContentIndexer(
            {"domain_classifier_model": "en_core_web_sm"}
        )

        # Get enhanced metadata
        indexed_items = enhanced_indexer.index_content([content_item])
        if indexed_items:
            enhanced_item = indexed_items[0]

            # Create document with ENHANCED metadata (25 fields)
            doc = Document(
                page_content=clean_content,
                metadata={
                    # Basic fields (7)
                    "content_type": "blog",
                    "filename": filename,
                    "title": enhanced_item.title,
                    "file_path": blog_file,
                    "priority": 2,  # Blog priority
                    "source": "beautifulhomes_asianpaints_com",
                    "url": enhanced_item.url,
                    # Enhanced domain information (6 fields)
                    "domain": enhanced_item.domain,
                    "domain_score": enhanced_item.domain_score,
                    "domain_keywords": enhanced_item.domain_keywords,
                    "domain_entities": enhanced_item.domain_entities,
                    "domain_reasoning": enhanced_item.domain_reasoning,
                    "domain_score_breakdown": enhanced_item.domain_score_breakdown,
                    # Enhanced intent information (5 fields)
                    "intent_type": enhanced_item.intent_type,
                    "intent_score": enhanced_item.intent_score,
                    "intent_keywords": enhanced_item.intent_keywords,
                    "intent_patterns": enhanced_item.intent_patterns,
                    "intent_reasoning": enhanced_item.intent_reasoning,
                    # Enhanced search & categorization (5 fields)
                    "search_keywords": enhanced_item.search_keywords,
                    "semantic_tags": enhanced_item.semantic_tags,
                    "content_summary": enhanced_item.content_summary,
                    "categories": enhanced_item.categories,
                    "indexed_tags": enhanced_item.indexed_tags,
                    # Performance metrics (2 fields)
                    "difficulty_level": enhanced_item.difficulty_level,
                    "estimated_read_time": enhanced_item.estimated_read_time,
                    # Timestamps (2 fields)
                    "indexed_at": enhanced_item.indexed_at,
                    "last_updated": enhanced_item.last_updated,
                },
            )

            return doc
        else:
            # Fallback to basic metadata if enhanced indexing fails
            logger.warning(
                f"Enhanced indexing failed for {blog_file}, using basic metadata"
            )
            return _create_basic_blog_document(
                blog_file, clean_content, title, domain_classifier
            )

    except Exception as e:
        logger.error(f"❌ Error processing blog {blog_file}: {e}")
        # Fallback to basic metadata
        try:
            return _create_basic_blog_document(
                blog_file, clean_content, title, domain_classifier
            )
        except:
            return None


def _create_basic_blog_document(
    blog_file: str,
    clean_content: str,
    title: str,
    domain_classifier: DynamicDomainClassifier,
) -> Document:
    """Fallback function to create basic blog document if enhanced indexing fails"""
    try:
        # Classify domain
        domain_result = domain_classifier.classify_domain(clean_content)

        # Calculate content quality score
        quality_score = calculate_blog_quality(clean_content)

        # Create basic document
        doc = Document(
            page_content=clean_content,
            metadata={
                "content_type": "blog",
                "filename": os.path.basename(blog_file),
                "title": title,
                "domain": domain_result.domain,
                "domain_confidence": domain_result.confidence,
                "quality_score": quality_score,
                "keywords": domain_result.keywords,
                "entities": domain_result.entities,
                "file_path": blog_file,
                "priority": 2,  # Blog priority (lower than products)
                "source": "beautifulhomes_asianpaints_com",
            },
        )
        return doc
    except Exception as e:
        logger.error(f"❌ Fallback blog processing also failed for {blog_file}: {e}")
        return None


def clean_blog_content(content: str) -> str:
    """
    Clean and preprocess blog content.

    Args:
        content: Raw blog content

    Returns:
        Cleaned content
    """
    # Remove HTML tags if present
    soup = BeautifulSoup(content, "html.parser")
    content = soup.get_text()

    # Remove markdown formatting
    content = markdown.markdown(content)
    soup = BeautifulSoup(content, "html.parser")
    content = soup.get_text()

    # Remove navigation and form elements
    lines = content.split("\n")
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        # Skip navigation, forms, and irrelevant content
        if any(
            skip in line.lower()
            for skip in [
                "navigation",
                "menu",
                "search",
                "subscribe",
                "newsletter",
                "cookie",
                "privacy",
                "terms",
                "contact us",
                "about us",
                "follow us",
                "social media",
                "share this",
                "related posts",
            ]
        ):
            continue

        # Skip very short lines that are likely navigation
        if len(line) < 10 and line.isupper():
            continue

        cleaned_lines.append(line)

    # Join and clean up
    content = " ".join(cleaned_lines)
    content = " ".join(content.split())  # Remove extra whitespace

    return content


def calculate_blog_quality(content: str) -> float:
    """
    Calculate a quality score for blog content.

    Args:
        content: Blog content

    Returns:
        Quality score between 0 and 1
    """
    if not content:
        return 0.0

    score = 0.0

    # Length score (longer content gets higher score)
    word_count = len(content.split())
    if word_count > 500:
        score += 0.3
    elif word_count > 200:
        score += 0.2
    elif word_count > 100:
        score += 0.1

    # Content structure score
    sentences = content.split(".")
    if len(sentences) > 10:
        score += 0.2
    elif len(sentences) > 5:
        score += 0.1

    # Practical content indicators
    practical_indicators = [
        "tip",
        "tips",
        "guide",
        "how to",
        "step",
        "steps",
        "example",
        "examples",
        "idea",
        "ideas",
        "design",
        "color",
        "colour",
        "material",
        "size",
        "dimension",
    ]

    practical_count = sum(
        1 for indicator in practical_indicators if indicator in content.lower()
    )
    if practical_count > 5:
        score += 0.3
    elif practical_count > 2:
        score += 0.2
    elif practical_count > 0:
        score += 0.1

    # Readability score (simple heuristic)
    avg_word_length = sum(len(word) for word in content.split()) / max(
        len(content.split()), 1
    )
    if avg_word_length < 6:  # Shorter words = more readable
        score += 0.2

    return min(score, 1.0)


def create_embeddings_in_batches(
    docs, embeddings, batch_size=EMBEDDING_BATCH_SIZE, incremental_indexer=None
):
    """
    Create embeddings with smart dynamic batch sizing to minimize API calls.

    Args:
        docs: List of documents to embed
        embeddings: OpenAI embeddings instance
        batch_size: Default batch size (will be adjusted dynamically)
        incremental_indexer: Smart incremental indexer for progress tracking

    Returns:
        FAISS vectorstore
    """
    print(f"🔍 Creating embeddings with HYBRID batch sizing...")

    # Separate products and blogs for different batch strategies
    product_docs = [d for d in docs if d.metadata.get("content_type") == "product"]
    blog_docs = [d for d in docs if d.metadata.get("content_type") == "blog"]

    print(f"📊 Content Distribution for Batching:")
    print(f"  - Products: {len(product_docs)} documents")
    print(f"  - Blogs: {len(blog_docs)} documents")

    # Calculate average tokens per content type
    if product_docs:
        product_tokens = sum(
            len(doc.page_content.split()) * 1.3 for doc in product_docs
        )
        avg_product_tokens = product_tokens / len(product_docs)
        print(f"  - Products: {avg_product_tokens:.0f} avg tokens per doc")

    if blog_docs:
        blog_tokens = sum(len(doc.page_content.split()) * 1.3 for doc in blog_docs)
        avg_blog_tokens = blog_tokens / len(blog_docs)
        print(f"  - Blogs: {avg_blog_tokens:.0f} avg tokens per doc")

    # HYBRID batch sizing strategy
    if product_docs and blog_docs:
        # Mixed content - use weighted average
        product_batch_size = 180  # Products get large batches (short content)
        blog_batch_size = 70  # Blogs get optimized batches (long content + enhanced metadata) - BUMPED!

        # Calculate weighted batch size
        total_docs = len(docs)
        product_ratio = len(product_docs) / total_docs
        blog_ratio = len(blog_docs) / total_docs

        smart_batch_size = int(
            (product_batch_size * product_ratio) + (blog_batch_size * blog_ratio)
        )

        print(f"🎯 HYBRID Batch Strategy:")
        print(f"  - Product batch size: {product_batch_size} (short content)")
        print(f"  - Blog batch size: {blog_batch_size} (long content)")
        print(f"  - Weighted average: {smart_batch_size}")

    elif product_docs:
        # Only products - use large batch size
        smart_batch_size = 180
        print(f"🎯 Product-only batch size: {smart_batch_size} (short content)")

    elif blog_docs:
        # Only blogs - use optimal batch size
        smart_batch_size = 75
        print(
            f"🎯 Blog-only batch size: {smart_batch_size} (long content) - Token-safe!"
        )

    else:
        # Fallback to content-based sizing
        total_tokens = sum(len(doc.page_content.split()) * 1.3 for doc in docs)
        avg_tokens_per_doc = total_tokens / len(docs)

        if avg_tokens_per_doc > 800:
            smart_batch_size = 70
        elif avg_tokens_per_doc > 500:
            smart_batch_size = 100
        elif avg_tokens_per_doc > 300:
            smart_batch_size = 150
        else:
            smart_batch_size = 200

        print(
            f"🎯 Fallback batch size: {smart_batch_size} (based on avg {avg_tokens_per_doc:.0f} tokens)"
        )

    # Start with first batch
    first_batch = docs[:smart_batch_size]
    print(f"📦 Processing first batch: {len(first_batch)} documents")

    vectorstore = FAISS.from_documents(first_batch, embeddings)
    print(f"✅ First batch processed successfully")

    # Track progress for first batch
    if incremental_indexer:
        update_build_progress(incremental_indexer, 1, "completed", len(first_batch))

    # Process remaining batches with DYNAMIC sizing based on content mix
    batch_num = 2
    i = smart_batch_size

    while i < len(docs):
        # DYNAMIC BATCH SIZE ADJUSTMENT based on actual content mix
        batch = docs[i : i + smart_batch_size]

        # Check content mix of this specific batch
        batch_products = [
            d for d in batch if d.metadata.get("content_type") == "product"
        ]
        batch_blogs = [d for d in batch if d.metadata.get("content_type") == "blog"]

        # Calculate expected tokens for this batch
        expected_tokens = (len(batch_products) * avg_product_tokens) + (
            len(batch_blogs) * avg_blog_tokens
        )

        # If batch will exceed token limit, reduce size dynamically
        if expected_tokens > 250000:  # Safe margin below 300k
            if len(batch_blogs) > len(batch_products):
                # Blog-heavy batch - use smaller size
                safe_batch_size = min(len(batch), blog_batch_size)
                batch = docs[i : i + safe_batch_size]
                print(
                    f"📦 Processing batch {batch_num}: {len(batch)} documents (REDUCED - blog-heavy, {expected_tokens:.0f} tokens)"
                )
            else:
                # Product-heavy batch - can use larger size
                safe_batch_size = min(len(batch), product_batch_size)
                batch = docs[i : i + safe_batch_size]
                print(
                    f"📦 Processing batch {batch_num}: {len(batch)} documents (OPTIMIZED - product-heavy, {expected_tokens:.0f} tokens)"
                )
        else:
            print(f"📦 Processing batch {batch_num}: {len(batch)} documents")

        try:
            # Add documents to existing vectorstore
            vectorstore.add_documents(batch)
            print(f"✅ Batch {batch_num} added successfully")

            # Track progress
            if incremental_indexer:
                update_build_progress(
                    incremental_indexer, batch_num, "completed", len(batch)
                )

            # Small delay to avoid rate limiting
            time.sleep(1)

            batch_num += 1
            i += len(batch)  # Move to next batch based on actual batch size

        except Exception as e:
            print(f"⚠️ Warning: Error processing batch {batch_num}: {e}")
            print(f"   Continuing with next batch...")

            # Track failed batch
            if incremental_indexer:
                update_build_progress(
                    incremental_indexer, batch_num, "failed", len(batch)
                )

            batch_num += 1
            i += len(batch)  # Move to next batch even on failure
            continue

    return vectorstore


def resume_failed_build(incremental_indexer, existing_index):
    """Resume a failed build from where it left off"""
    print("🔄 Resuming failed build...")

    # Get resume information
    resume_info = incremental_indexer.get_resume_point()

    if resume_info.get("existing_index"):
        print(f"📊 Resume Status:")
        print(
            f"  - Existing index found with {resume_info['documents_processed']} documents"
        )
        print(f"  - No need to rebuild - index is complete!")
        return existing_index
    else:
        completed_batches = resume_info["completed_batches"]
        print(f"📊 Resume Status:")
        print(f"  - Completed batches: {len(completed_batches)}")
        print(f"  - Documents already processed: {resume_info['total_processed']}")

        # Calculate remaining documents to process
        total_docs = 6438  # Total documents from previous run
        remaining_docs = total_docs - resume_info["total_processed"]

        if remaining_docs <= 0:
            print("✅ All documents already processed!")
            return existing_index
        else:
            print(f"🔄 Need to process {remaining_docs} remaining documents...")
            # For now, return existing index and let main function handle remaining
            return existing_index


def update_build_progress(incremental_indexer, batch_num, status, docs_processed):
    """Update build progress for resumability"""
    batch_info = {
        "status": "in_progress",
        "completed_batches": [f"batch_{i}" for i in range(1, int(batch_num) + 1)],
        "total_documents": docs_processed,
        "processed_documents": docs_processed,
        "last_updated": datetime.now().isoformat(),
    }

    if status == "completed":
        batch_info["status"] = "completed"

    incremental_indexer.update_build_progress(batch_info)


def build_unified_faiss_index():
    """Build unified FAISS index with both products and blogs using smart incremental system"""
    print("🔧 Building Unified FAISS Index (Products + Blogs)...")

    # Initialize smart incremental indexer
    print("🧠 Initializing Smart Incremental Indexer...")
    incremental_indexer = SmartIncrementalIndexer(INDEX_DIR)

    # Check if we can resume a failed build
    resume_info = incremental_indexer.get_resume_point()
    if resume_info["can_resume"]:
        print(f"🔄 {resume_info['resume_message']}")

        if resume_info.get("existing_index"):
            print(
                f"   - Documents already processed: {resume_info['documents_processed']}"
            )
            print("🔄 Resuming with existing index...")
            existing_index = incremental_indexer.load_existing_index()
            if existing_index:
                print("✅ Existing index loaded successfully")
                # Continue processing from where we left off
                return resume_failed_build(incremental_indexer, existing_index)
        else:
            print(f"   - Completed batches: {len(resume_info['completed_batches'])}")
            print(f"   - Failed batches: {len(resume_info['failed_batches'])}")
            print(f"   - Documents processed: {resume_info['total_processed']}")
            print("🔄 Resuming failed build...")
            existing_index = incremental_indexer.load_existing_index()
            if existing_index:
                print("✅ Existing index loaded successfully")
                # Continue processing from where we left off
                return resume_failed_build(incremental_indexer, existing_index)

    # Start fresh build
    print("🚀 Starting fresh build with smart incremental system...")

    # SMART CLEANUP: Only clean up if index is corrupted or incomplete
    index_faiss_path = os.path.join(INDEX_DIR, "index.faiss")
    index_pkl_path = os.path.join(INDEX_DIR, "index.pkl")

    # Check if we have a potentially valid index
    has_potential_index = os.path.exists(index_faiss_path) and os.path.exists(
        index_pkl_path
    )

    if has_potential_index:
        print("🔍 Found existing index files - checking if they're valid...")
        try:
            # Try to load the existing index to see if it's corrupted
            existing_index = FAISS.load_local(INDEX_DIR, OpenAIEmbeddings())
            print("✅ Existing index is valid - will attempt to resume from there")
            print(
                "💡 If you want to force a fresh build, manually delete the index files"
            )
            # Don't delete - preserve the potentially valid index
        except Exception as e:
            print(f"⚠️ Existing index appears corrupted: {e}")
            print("🧹 Cleaning up corrupted index files...")
            for file in ["index.faiss", "index.pkl"]:
                file_path = os.path.join(INDEX_DIR, file)
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                        print(f"🗑️ Removed {file}")
                    except Exception as cleanup_error:
                        print(f"⚠️ Could not remove {file}: {cleanup_error}")
    else:
        print("🚀 No existing index found - starting fresh build")

    all_docs = []
    category_summary = {}
    blog_summary = {}

    # Initialize domain classifier
    print("🧠 Initializing Dynamic Domain Classifier...")
    domain_classifier = DynamicDomainClassifier()

    # 1. PROCESS PRODUCTS
    print("\n📦 Processing Product Data...")
    excel_file = os.path.join(DATA_DIR, "BH_PD.xlsx")
    print(f"📂 Loading product data from: {excel_file}")

    try:
        df = pd.read_excel(excel_file)
        print(f"✅ Loaded {len(df)} product rows from Excel file")
    except Exception as e:
        print(f"❌ Error loading Excel file: {e}")
        return

    # Generate dynamic product type mappings
    product_type_mappings = generate_product_type_mappings(df)

    # Save product type mappings to JSON file
    mappings_file = os.path.join(INDEX_DIR, "product_type_mappings.json")
    with open(mappings_file, "w") as f:
        json.dump(product_type_mappings, f, indent=2)
    print(f"💾 Product type mappings saved to: {mappings_file}")

    # Process products (existing logic)
    if "main_category" in df.columns:
        unique_categories = df["main_category"].unique()
        print(f"🔍 Found product categories: {unique_categories}")

        for category in unique_categories:
            if pd.isna(category):
                continue

            normalized_category = str(category).lower()
            category_df = df[df["main_category"] == category].copy()

            print(f"📊 Processing category '{category}': {len(category_df)} products")

            # Store category summary
            category_summary[normalized_category] = {
                "file": os.path.basename(excel_file),
                "count": len(category_df),
                "content_type": "product",
                "priority": 1,
            }

            # Create product documents (existing logic)
            for i, row in category_df.iterrows():
                content_parts = []

                # Basic product information
                if "title" in row and pd.notna(row["title"]):
                    content_parts.append(f"Title: {row['title']}")
                if "pdp_header" in row and pd.notna(row["pdp_header"]):
                    content_parts.append(f"Description: {row['pdp_header']}")
                if "detailed_product_description" in row and pd.notna(
                    row["detailed_product_description"]
                ):
                    content_parts.append(
                        f"Detailed Description: {row['detailed_product_description']}"
                    )

                # Product image
                if "featuredImg" in row and pd.notna(row["featuredImg"]):
                    content_parts.append(f"Product Image: {row['featuredImg']}")

                # Category information
                if "main_category" in row and pd.notna(row["main_category"]):
                    content_parts.append(f"Main Category: {row['main_category']}")
                if "sub_category" in row and pd.notna(row["sub_category"]):
                    content_parts.append(f"Sub Category: {row['sub_category']}")

                # Product specifications
                if "primary_material" in row and pd.notna(row["primary_material"]):
                    content_parts.append(f"Primary Material: {row['primary_material']}")
                if "secondary_material" in row and pd.notna(row["secondary_material"]):
                    content_parts.append(
                        f"Secondary Material: {row['secondary_material']}"
                    )
                if "colour" in row and pd.notna(row["colour"]):
                    content_parts.append(f"Color: {row['colour']}")
                if "size" in row and pd.notna(row["size"]):
                    content_parts.append(f"Size: {row['size']}")

                # Brand and style information
                if "brand_name" in row and pd.notna(row["brand_name"]):
                    content_parts.append(f"Brand: {row['brand_name']}")
                if "style" in row and pd.notna(row["style"]):
                    content_parts.append(f"Style: {row['style']}")

                # Price information
                if "mrp" in row and pd.notna(row["mrp"]):
                    content_parts.append(f"Price: {row['mrp']}")
                if "discounted_price" in row and pd.notna(row["discounted_price"]):
                    content_parts.append(f"Discounted Price: {row['discounted_price']}")

                # Calculate discount percentage
                if (
                    pd.notna(row.get("mrp"))
                    and pd.notna(row.get("discounted_price"))
                    and float(str(row.get("mrp", 0) or 0).replace(",", "")) > 0
                    and float(str(row.get("discounted_price", 0) or 0).replace(",", ""))
                    > 0
                ):
                    discount_pct = round(
                        (
                            (
                                float(str(row.get("mrp", 0) or 0).replace(",", ""))
                                - float(
                                    str(row.get("discounted_price", 0) or 0).replace(
                                        ",", ""
                                    )
                                )
                            )
                            / float(str(row.get("mrp", 1) or 1).replace(",", ""))
                        )
                        * 100
                    )
                    content_parts.append(f"Discount Percentage: {discount_pct}%")

                # Add URL and other details
                if "url" in row and pd.notna(row["url"]):
                    content_parts.append(f"Product URL: {row['url']}")
                if "warranty" in row and pd.notna(row["warranty"]):
                    content_parts.append(f"Warranty: {row['warranty']}")

                doc_content = " | ".join(content_parts)

                doc = Document(
                    page_content=doc_content,
                    metadata={
                        "content_type": "product",
                        "row": i,
                        "file": excel_file,
                        "category": normalized_category,
                        "main_category": str(row.get("main_category", "")),
                        "sub_category": str(row.get("sub_category", "")),
                        "filename": os.path.basename(excel_file),
                        "title": str(row.get("title", "")),
                        "price": str(row.get("mrp", "")),
                        "url": str(row.get("url", "")),
                        "product_image": str(row.get("featuredImg", "")),
                        "warranty": str(row.get("warranty", "")),
                        "brand_name": str(row.get("brand_name", "")),
                        "primary_material": str(row.get("primary_material", "")),
                        "secondary_material": str(row.get("secondary_material", "")),
                        "colour": str(row.get("colour", "")),
                        "size": str(row.get("size", "")),
                        "style": str(row.get("style", "")),
                        "priority": 1,  # Product priority (higher than blogs)
                    },
                )
                all_docs.append(doc)
    else:
        print(f"❌ No main_category column found in {excel_file}")
        return

    print(f"📦 Total product documents created: {len(all_docs)}")

    # 2. PROCESS BLOGS
    print("\n📚 Processing Blog Content...")
    blog_files = get_all_blog_files(BLOGS_DIR)

    if blog_files:
        print(f"🔍 Processing {len(blog_files)} blog files...")

        for i, blog_file in enumerate(blog_files, 1):
            print(f"Processing blog {i}/{len(blog_files)}")

            doc = process_blog_content(blog_file, domain_classifier)
            if doc:
                all_docs.append(doc)

                # Update blog summary
                domain = doc.metadata.get("domain", "UNKNOWN")
                if domain not in blog_summary:
                    blog_summary[domain] = {
                        "count": 0,
                        "avg_quality": 0.0,
                        "total_quality": 0.0,
                    }

                blog_summary[domain]["count"] += 1
                blog_summary[domain]["total_quality"] += doc.metadata.get(
                    "quality_score", 0.0
                )
                blog_summary[domain]["avg_quality"] = (
                    blog_summary[domain]["total_quality"]
                    / blog_summary[domain]["count"]
                )

        print(
            f"📚 Total blog documents created: {len([d for d in all_docs if d.metadata.get('content_type') == 'blog'])}"
        )
    else:
        print("⚠️ No blog files found to process")

    # 3. CREATE UNIFIED INDEX
    print(f"\n🔧 Creating Unified Index with {len(all_docs)} total documents...")

    # Show content type distribution
    product_count = len(
        [d for d in all_docs if d.metadata.get("content_type") == "product"]
    )
    blog_count = len([d for d in all_docs if d.metadata.get("content_type") == "blog"])

    print(f"📊 Content Distribution:")
    print(f"  - Products: {product_count}")
    print(f"  - Blogs: {blog_count}")
    print(f"  - Total: {len(all_docs)}")

    # Show domain distribution for blogs
    if blog_summary:
        print(f"\n🏷️ Blog Domain Distribution:")
        for domain, info in blog_summary.items():
            print(
                f"  - {domain}: {info['count']} blogs (avg quality: {info['avg_quality']:.2f})"
            )

    # Save unified metadata
    unified_metadata = {
        "total_documents": len(all_docs),
        "content_types": {"products": product_count, "blogs": blog_count},
        "product_categories": category_summary,
        "blog_domains": blog_summary,
        "index_info": {
            "type": "unified",
            "description": "Unified index containing both products and blogs with dynamic domain classification",
        },
    }

    metadata_file = os.path.join(INDEX_DIR, "unified_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(unified_metadata, f, indent=2)
    print(f"💾 Unified metadata saved to: {metadata_file}")

    # Smart chunking: only split if necessary
    print("✂️ Analyzing content for optimal chunking...")

    # Separate products and blogs for different chunking strategies
    product_docs = [d for d in all_docs if d.metadata.get("content_type") == "product"]
    blog_docs = [d for d in all_docs if d.metadata.get("content_type") == "blog"]

    print(f"  - Products: {len(product_docs)} (usually short, no splitting needed)")
    print(f"  - Blogs: {len(blog_docs)} (may need splitting)")

    # Products: keep as-is (usually short)
    final_docs = product_docs.copy()

    # Blogs: only split if very long (>1000 tokens) to reduce total documents
    if blog_docs:
        # Analyze blog lengths first
        long_blogs = []
        short_blogs = []

        for blog in blog_docs:
            word_count = len(blog.page_content.split())
            if word_count > 800:  # Very long blogs only
                long_blogs.append(blog)
            else:
                short_blogs.append(blog)

        print(f"  - Short blogs (≤800 words): {len(short_blogs)} (no splitting)")
        print(f"  - Long blogs (>800 words): {len(long_blogs)} (will split)")

        # Keep short blogs as-is
        final_docs.extend(short_blogs)

        # Only split very long blogs
        if long_blogs:
            text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            split_long_blogs = text_splitter.split_documents(long_blogs)
            final_docs.extend(split_long_blogs)
            print(
                f"  - Long blogs split: {len(long_blogs)} → {len(split_long_blogs)} chunks"
            )

        print(
            f"  - Total blogs after optimization: {len(short_blogs) + len(long_blogs)} → {len(final_docs) - len(product_docs)} chunks"
        )

    print(f"✂️ Final documents for embedding: {len(final_docs)}")
    split_docs = final_docs

    # Estimate API calls for transparency - HYBRID strategy with ENHANCED METADATA
    # Your content: 5,302 products + 1,136 blogs (now with 27 metadata fields per blog)
    product_ratio = 5302 / 6438  # 82.3%
    blog_ratio = 1136 / 6438  # 17.7%

    # Hybrid batch sizing - ADJUSTED for enhanced metadata (27 fields vs 7 fields)
    product_batch_size = 180  # Products (short content)
    blog_batch_size = 70  # Blogs (long content + enhanced metadata) - Token-safe!

    # Weighted average batch size
    hybrid_batch_size = int(
        (product_batch_size * product_ratio) + (blog_batch_size * blog_ratio)
    )

    estimated_api_calls = max(1, len(split_docs) // hybrid_batch_size)

    print(f"📊 HYBRID Strategy Analysis (Enhanced Metadata):")
    print(
        f"  - Products: {product_ratio:.1%} of content → Batch size: {product_batch_size}"
    )
    print(
        f"  - Blogs: {blog_ratio:.1%} of content → Batch size: {blog_batch_size} (enhanced metadata)"
    )
    print(f"  - Weighted batch size: {hybrid_batch_size}")
    print(f"  - Estimated API calls: {estimated_api_calls}")
    print(f"💰 Estimated cost: ~${estimated_api_calls * 0.01:.2f}")
    print(
        f"💡 Enhanced metadata impact: +{len(all_docs) * 20} additional metadata fields"
    )

    if OPENAI_API_KEY is None:
        raise ValueError(
            "Missing OpenAI API Key. Please set OPENAI_API_KEY in your environment."
        )

    print("🔍 Creating embeddings...")
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Create embeddings in batches to avoid token limits
    vectorstore = create_embeddings_in_batches(
        split_docs, embeddings, incremental_indexer=incremental_indexer
    )

    # Save the index with smart incremental system
    print("💾 Saving index with smart incremental system...")
    incremental_indexer.save_index_state(vectorstore, unified_metadata)
    incremental_indexer.save_file_hashes()

    # Save the index
    vectorstore.save_local(INDEX_DIR)
    print(f"✅ Unified FAISS index saved to {INDEX_DIR}")

    # Mark build as completed - use actual batch count from the function
    vectorstore = create_embeddings_in_batches(
        split_docs, embeddings, incremental_indexer=incremental_indexer
    )

    # Get the actual batch count from the incremental indexer
    if incremental_indexer and hasattr(incremental_indexer, "get_build_progress"):
        progress = incremental_indexer.get_build_progress()
        completed_batches = progress.get("completed_batches", [])
        final_batch_num = len(completed_batches) if completed_batches else 1
        update_build_progress(
            incremental_indexer, final_batch_num, "completed", len(split_docs)
        )
    else:
        # Fallback if incremental indexer not available
        update_build_progress(incremental_indexer, 1, "completed", len(split_docs))

    # Print final summary
    print("\n🎉 Unified Indexing completed successfully!")
    print(f"📊 Total documents indexed: {len(all_docs)}")
    print(f"📦 Products: {product_count}")
    print(f"📚 Blogs: {blog_count}")
    print(f"🏷️ Blog domains: {len(blog_summary)}")

    # Save domain classifier statistics
    domain_stats = domain_classifier.get_domain_statistics()
    domain_stats_file = os.path.join(INDEX_DIR, "domain_classifier_stats.json")
    with open(domain_stats_file, "w") as f:
        json.dump(domain_stats, f, indent=2)
    print(f"💾 Domain classifier statistics saved to: {domain_stats_file}")


if __name__ == "__main__":
    build_unified_faiss_index()
