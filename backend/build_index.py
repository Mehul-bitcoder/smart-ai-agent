#!/usr/bin/env python3
"""
Simplified Unified FAISS Index Builder

This script builds a unified FAISS index from both Excel product files and blog content
optimized to use 70-80 API calls for 6438 documents.
"""

import os
import pandas as pd
from glob import glob
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
from env_loader import load_environment_vars
import json
import markdown
from bs4 import BeautifulSoup
import logging
import time
import math

# Load environment variables from .env file with override precedence
load_environment_vars()

# Import config after loading environment variables
from config import get_openai_key, validate_openai_key
from rag.facet_tagger import FacetTagger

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
BLOGS_DIR = os.path.join(DATA_DIR, "cleaned_blogs")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "data_source", "faiss_index")
os.makedirs(INDEX_DIR, exist_ok=True)
PRODUCTS_INDEX_DIR = os.path.join(
    os.path.dirname(__file__), "data_source", "faiss_products"
)
os.makedirs(PRODUCTS_INDEX_DIR, exist_ok=True)
CATALOG_LEXICON_PATH = os.path.join(
    os.path.dirname(__file__), "data_source", "catalog_lexicon.json"
)


def _save_catalog_lexicon(product_docs: list[Document]) -> None:
    """Build and persist catalog-driven lexicon (main categories and subcategories)."""
    try:
        mains: set[str] = set()
        sub_by_main: dict[str, set[str]] = {}

        for d in product_docs:
            if d.metadata.get("content_type") != "product":
                continue
            main = str(d.metadata.get("main_category", "")).strip()
            sub = str(d.metadata.get("sub_category", "")).strip()
            if not main:
                continue
            mains.add(main)
            sub_by_main.setdefault(main, set())
            if sub:
                sub_by_main[main].add(sub)

        lex = {
            "main_categories": sorted(mains),
            "sub_categories_by_main": {k: sorted(v) for k, v in sub_by_main.items()},
        }
        with open(CATALOG_LEXICON_PATH, "w", encoding="utf-8") as f:
            json.dump(lex, f, ensure_ascii=False, indent=2)
        print(f"📘 Catalog lexicon saved: {CATALOG_LEXICON_PATH}")
    except Exception as e:
        print(f"⚠️ Failed to save catalog lexicon: {e}")


# Optimized batch size for 70-80 API calls
# Target: 6438 docs / 80 calls = ~80 docs per call
# Target: 6438 docs / 70 calls = ~92 docs per call
OPTIMAL_BATCH_SIZE = 85  # Sweet spot for 75-76 API calls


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


def process_blog_content(blog_file: str) -> Document:
    """
    Process a single blog file and return a Document object with basic metadata.
    """
    try:
        with open(blog_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Extract filename and title
        filename = os.path.basename(blog_file)
        # Better title extraction - handle hyphens and remove .html extensions
        title = (
            filename.replace(".md", "")
            .replace(".html", "")
            .replace("-", " ")
            .replace("_", " ")
            .title()
        )

        # Clean markdown content
        clean_content = clean_blog_content(content)

        # Create document with title included in content for better embedding
        # This ensures title keywords are searchable and rank highly
        enhanced_content = f"{title}\n\n{clean_content}"

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "content_type": "blog",
                "filename": filename,
                "title": title,
                "file_path": blog_file,
                "priority": 2,  # Blog priority
                "source": "beautifulhomes_asianpaints_com",
                "url": f"/blog/{filename}",
            },
        )

        return doc

    except Exception as e:
        logger.error(f"❌ Error processing blog {blog_file}: {e}")
        return None


def clean_blog_content(content: str) -> str:
    """
    Clean and preprocess blog content.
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


def create_embeddings_in_batches(docs, embeddings, batch_size=OPTIMAL_BATCH_SIZE):
    """
    Create embeddings with optimal batch sizing for 70-80 API calls.
    """
    print(f"🔍 Creating embeddings with optimal batch size: {batch_size}")
    print(f"📊 Target: {len(docs)} documents in ~{len(docs)//batch_size} API calls")

    # Start with first batch
    first_batch = docs[:batch_size]
    print(f"📦 Processing first batch: {len(first_batch)} documents")

    vectorstore = FAISS.from_documents(first_batch, embeddings)
    print(f"✅ First batch processed successfully")

    # Process remaining batches
    batch_num = 2
    i = batch_size

    while i < len(docs):
        batch = docs[i : i + batch_size]
        print(f"📦 Processing batch {batch_num}: {len(batch)} documents")

        try:
            # Add documents to existing vectorstore
            vectorstore.add_documents(batch)
            print(f"✅ Batch {batch_num} added successfully")

            # Small delay to avoid rate limiting
            time.sleep(0.5)

            batch_num += 1
            i += batch_size

        except Exception as e:
            print(f"⚠️ Warning: Error processing batch {batch_num}: {e}")
            print(f"   Continuing with next batch...")
            batch_num += 1
            i += batch_size
            continue

    return vectorstore


def build_unified_faiss_index():
    """Build unified FAISS index with both products and blogs optimized for 70-80 API calls"""
    print("🔧 Building Unified FAISS Index (Products + Blogs)...")
    print(f"🎯 Target: 6438 documents in 70-80 API calls")
    print("📚 Note: Blogs are already processed and cleaned - building index only")

    # Clean up any existing index
    index_faiss_path = os.path.join(INDEX_DIR, "index.faiss")
    index_pkl_path = os.path.join(INDEX_DIR, "index.pkl")

    for file in ["index.faiss", "index.pkl"]:
        file_path = os.path.join(INDEX_DIR, file)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"🗑️ Removed existing {file}")
            except Exception as cleanup_error:
                print(f"⚠️ Could not remove {file}: {cleanup_error}")

    all_docs = []
    category_summary = {}
    blog_summary = {}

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

    # Process products
    tagger = FacetTagger()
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

            # Create product documents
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

                # Room information
                if "by_room" in row and pd.notna(row["by_room"]):
                    content_parts.append(f"Rooms: {row['by_room']}")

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

                # Tag facets dynamically (rules → similarity → LLM)
                norm_meta = tagger.tag(
                    str(row.get("title", "")),
                    doc_content,
                    {
                        "main_category": str(row.get("main_category", "")),
                        "sub_category": str(row.get("sub_category", "")),
                        "brand_name": str(row.get("brand_name", "")),
                    },
                )

                # Derive short description from preferred columns
                short_desc = ""
                if pd.notna(row.get("pdp_header")):
                    short_desc = str(row.get("pdp_header", ""))
                elif pd.notna(row.get("detailed_product_description")):
                    short_desc = str(row.get("detailed_product_description", ""))

                # Extract rooms
                rooms_list = []
                if "by_room" in row and pd.notna(row["by_room"]):
                    rooms_str = str(row["by_room"]).lower()
                    # Split by comma and trim whitespace
                    rooms_list = [r.strip() for r in rooms_str.split(",")]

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
                        # Preferred description field for UI consumption
                        "description": short_desc,
                        "warranty": str(row.get("warranty", "")),
                        "brand_name": str(row.get("brand_name", "")),
                        "primary_material": str(row.get("primary_material", "")),
                        "secondary_material": str(row.get("secondary_material", "")),
                        "colour": str(row.get("colour", "")),
                        "size": str(row.get("size", "")),
                        "style": str(row.get("style", "")),
                        "priority": 1,  # Product priority (higher than blogs)
                        "rooms": rooms_list,  # Add rooms to metadata
                        "attributes": norm_meta,
                    },
                )
                all_docs.append(doc)
    else:
        print(f"❌ No main_category column found in {excel_file}")
        return

    print(f"📦 Total product documents created: {len(all_docs)}")
    # Persist catalog lexicon from created product docs
    _save_catalog_lexicon(all_docs)

    # 2. LOAD EXISTING CLEANED BLOGS (no processing needed)
    print("\n📚 Loading Existing Cleaned Blog Data...")

    # Check if cleaned blogs directory exists
    if not os.path.exists(BLOGS_DIR):
        print(f"⚠️ Cleaned blogs directory not found: {BLOGS_DIR}")
        print("   Skipping blog loading - will build index with products only")
        blog_count = 0
    else:
        # Look for markdown files with cleaned blog data
        blog_md_files = glob(os.path.join(BLOGS_DIR, "*.md"))

        if blog_md_files:
            print(f"🔍 Found {len(blog_md_files)} cleaned blog markdown files")

            for md_file in blog_md_files:
                try:
                    with open(md_file, "r", encoding="utf-8") as f:
                        blog_content = f.read()

                    # Extract title from filename or first heading
                    filename = os.path.basename(md_file)
                    title = (
                        filename.replace(".md", "")
                        .replace("_", " ")
                        .replace("beautifulhomes_asianpaints_com_blogs_", "")
                        .title()
                    )

                    # Clean the content (remove markdown formatting)
                    clean_content = clean_blog_content(blog_content)

                    # Create document from cleaned blog data
                    doc = Document(
                        page_content=clean_content,
                        metadata={
                            "content_type": "blog",
                            "filename": filename,
                            "title": title,
                            "file_path": md_file,
                            "priority": 2,  # Blog priority
                            "source": "beautifulhomes_asianpaints_com",
                            "url": f"/blog/{filename}",
                        },
                    )
                    all_docs.append(doc)

                    # Update blog summary
                    domain = "interior_design"  # Default domain
                    if domain not in blog_summary:
                        blog_summary[domain] = {"count": 0}
                    blog_summary[domain]["count"] += 1

                except Exception as e:
                    print(f"⚠️ Error loading blog file {md_file}: {e}")
                    continue

            blog_count = len(
                [d for d in all_docs if d.metadata.get("content_type") == "blog"]
            )
            print(f"📚 Total cleaned blog documents loaded: {blog_count}")
        else:
            print("⚠️ No cleaned blog markdown files found")
            blog_count = 0

    # 3. CREATE UNIFIED INDEX
    print(f"\n🔧 Creating Unified Index with {len(all_docs)} total documents...")

    # Show content type distribution
    product_count = len(
        [d for d in all_docs if d.metadata.get("content_type") == "product"]
    )

    print(f"📊 Content Distribution:")
    print(f"  - Products: {product_count}")
    print(f"  - Blogs: {blog_count}")
    print(f"  - Total: {len(all_docs)}")

    # Show domain distribution for blogs
    if blog_summary:
        print(f"\n🏷️ Blog Domain Distribution:")
        for domain, info in blog_summary.items():
            print(f"  - {domain}: {info['count']} blogs")

    # Save unified metadata
    unified_metadata = {
        "total_documents": len(all_docs),
        "content_types": {"products": product_count, "blogs": blog_count},
        "product_categories": category_summary,
        "blog_domains": blog_summary,
        "index_info": {
            "type": "unified",
            "description": "Unified index containing both products and cleaned blogs",
        },
    }

    metadata_file = os.path.join(INDEX_DIR, "unified_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(unified_metadata, f, indent=2)
    print(f"💾 Unified metadata saved to: {metadata_file}")

    # Simple chunking strategy - only split very long blogs
    print("✂️ Analyzing content for optimal chunking...")

    # Separate products and blogs for different chunking strategies
    product_docs = [d for d in all_docs if d.metadata.get("content_type") == "product"]
    blog_docs = [d for d in all_docs if d.metadata.get("content_type") == "blog"]

    print(f"  - Products: {len(product_docs)} (no splitting needed)")
    print(f"  - Blogs: {len(blog_docs)} (minimal splitting)")

    # Products: keep as-is (usually short)
    final_docs = product_docs.copy()

    # Blogs: only split if very long (>1000 words) to keep total docs manageable
    if blog_docs:
        # Analyze blog lengths first
        long_blogs = []
        short_blogs = []

        for blog in blog_docs:
            word_count = len(blog.page_content.split())
            if word_count > 1000:  # Only split very long blogs
                long_blogs.append(blog)
            else:
                short_blogs.append(blog)

        print(f"  - Short blogs (≤1000 words): {len(short_blogs)} (no splitting)")
        print(f"  - Long blogs (>1000 words): {len(long_blogs)} (will split)")

        # Keep short blogs as-is
        final_docs.extend(short_blogs)

        # Only split very long blogs
        if long_blogs:
            text_splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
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

    # Calculate optimal batch size for 70-80 API calls
    target_api_calls = 75  # Sweet spot between 70-80
    optimal_batch_size = max(1, len(split_docs) // target_api_calls)

    print(f"📊 Optimization Analysis:")
    print(f"  - Target API calls: {target_api_calls}")
    print(f"  - Documents: {len(split_docs)}")
    print(f"  - Optimal batch size: {optimal_batch_size}")
    print(f"  - Expected API calls: {len(split_docs) // optimal_batch_size}")
    print(f"💰 Estimated cost: ~${(len(split_docs) // optimal_batch_size) * 0.01:.2f}")

    if OPENAI_API_KEY is None:
        raise ValueError(
            "Missing OpenAI API Key. Please set OPENAI_API_KEY in your environment."
        )

    print("🔍 Creating embeddings...")
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Create embeddings in batches
    vectorstore = create_embeddings_in_batches(
        split_docs, embeddings, optimal_batch_size
    )

    # Save the index
    vectorstore.save_local(INDEX_DIR)
    print(f"✅ Unified FAISS index saved to {INDEX_DIR}")

    # Print final summary
    print("\n🎉 Unified Indexing completed successfully!")
    print(f"📊 Total documents indexed: {len(all_docs)}")
    print(f"📦 Products: {product_count}")
    print(f"📚 Blogs: {blog_count}")
    print(f"🏷️ Blog domains: {len(blog_summary)}")
    print(f"🔢 Final documents after chunking: {len(split_docs)}")
    print(f"📞 API calls used: ~{len(split_docs) // optimal_batch_size}")


def build_blogs_faiss_index():
    """Build a separate FAISS index containing ONLY blogs."""
    print("\n🔧 Building Blogs-only FAISS Index…")

    # Create blogs index directory
    blogs_index_dir = os.path.join(
        os.path.dirname(__file__), "data_source", "faiss_blogs"
    )
    os.makedirs(blogs_index_dir, exist_ok=True)
    print(f"📂 Output dir: {blogs_index_dir}")

    # Clean existing blogs index
    for file in ["index.faiss", "index.pkl"]:
        file_path = os.path.join(blogs_index_dir, file)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"🗑️ Removed existing {file} from blogs index")
            except Exception as cleanup_error:
                print(f"⚠️ Could not remove {file}: {cleanup_error}")

    # Load blog files
    blog_md_files = glob(os.path.join(BLOGS_DIR, "*.md"))

    if not blog_md_files:
        print("⚠️ No blog markdown files found; aborting blogs-only build")
        return

    print(f"📚 Found {len(blog_md_files)} blog markdown files")

    # Process blog files
    all_blog_docs = []
    for md_file in blog_md_files:
        try:
            with open(md_file, "r", encoding="utf-8") as f:
                blog_content = f.read()

            # Extract title from filename
            filename = os.path.basename(md_file)
            title = (
                filename.replace(".md", "")
                .replace("_", " ")
                .replace("beautifulhomes_asianpaints_com_blogs_", "")
                .title()
            )

            # Clean the content
            clean_content = clean_blog_content(blog_content)

            # Create document
            doc = Document(
                page_content=clean_content,
                metadata={
                    "content_type": "blog",
                    "filename": filename,
                    "title": title,
                    "file_path": md_file,
                    "priority": 2,
                    "source": "beautifulhomes_asianpaints_com",
                    "url": f"/blog/{filename}",
                },
            )
            all_blog_docs.append(doc)

        except Exception as e:
            print(f"⚠️ Error loading blog file {md_file}: {e}")
            continue

    print(f"📚 Total blog documents for blogs-only index: {len(all_blog_docs)}")

    if not all_blog_docs:
        print("⚠️ No blog docs to index; aborting blogs-only build")
        return

    if OPENAI_API_KEY is None:
        raise ValueError(
            "Missing OpenAI API Key. Please set OPENAI_API_KEY in your environment."
        )

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Blogs are typically longer; use smaller batch size
    blogs_target_calls = 20  # Aim to finish in ~20 calls for better reliability
    blogs_batch_size = max(50, math.ceil(len(all_blog_docs) / blogs_target_calls))
    blogs_batch_size = min(blogs_batch_size, 100)  # Cap to avoid large requests

    print(
        f"🔧 Blogs embedding plan: {len(all_blog_docs)} docs, batch={blogs_batch_size}, expected calls≈{math.ceil(len(all_blog_docs)/blogs_batch_size)}"
    )
    print(
        f"💰 Estimated cost: ~${math.ceil(len(all_blog_docs)/blogs_batch_size) * 0.01:.2f}"
    )

    vectorstore = create_embeddings_in_batches(
        all_blog_docs, embeddings, blogs_batch_size
    )
    vectorstore.save_local(blogs_index_dir)
    print(f"✅ Blogs FAISS index saved to {blogs_index_dir}")


def build_products_faiss_index():
    """Build a separate FAISS index containing ONLY products."""
    print("\n🔧 Building Products-only FAISS Index…")
    print(f"📂 Output dir: {PRODUCTS_INDEX_DIR}")

    # Clean existing products index
    for file in ["index.faiss", "index.pkl"]:
        file_path = os.path.join(PRODUCTS_INDEX_DIR, file)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"🗑️ Removed existing {file} from products index")
            except Exception as cleanup_error:
                print(f"⚠️ Could not remove {file}: {cleanup_error}")

    excel_file = os.path.join(DATA_DIR, "BH_PD.xlsx")
    print(f"📂 Loading product data from: {excel_file}")

    try:
        df = pd.read_excel(excel_file)
        print(f"✅ Loaded {len(df)} product rows from Excel file")
    except Exception as e:
        print(f"❌ Error loading Excel file: {e}")
        return

    # Build product documents (same as unified path)
    all_product_docs = []
    if "main_category" in df.columns:
        unique_categories = df["main_category"].unique()
        for category in unique_categories:
            if pd.isna(category):
                continue
            normalized_category = str(category).lower()
            category_df = df[df["main_category"] == category].copy()
            for i, row in category_df.iterrows():
                parts = []
                if "title" in row and pd.notna(row["title"]):
                    parts.append(f"Title: {row['title']}")
                if "pdp_header" in row and pd.notna(row["pdp_header"]):
                    parts.append(f"Description: {row['pdp_header']}")
                if "detailed_product_description" in row and pd.notna(
                    row["detailed_product_description"]
                ):
                    parts.append(
                        f"Detailed Description: {row['detailed_product_description']}"
                    )
                if "featuredImg" in row and pd.notna(row["featuredImg"]):
                    parts.append(f"Product Image: {row['featuredImg']}")
                if "main_category" in row and pd.notna(row["main_category"]):
                    parts.append(f"Main Category: {row['main_category']}")
                if "sub_category" in row and pd.notna(row["sub_category"]):
                    parts.append(f"Sub Category: {row['sub_category']}")
                if "primary_material" in row and pd.notna(row["primary_material"]):
                    parts.append(f"Primary Material: {row['primary_material']}")
                if "secondary_material" in row and pd.notna(row["secondary_material"]):
                    parts.append(f"Secondary Material: {row['secondary_material']}")
                if "colour" in row and pd.notna(row["colour"]):
                    parts.append(f"Color: {row['colour']}")
                if "size" in row and pd.notna(row["size"]):
                    parts.append(f"Size: {row['size']}")
                if "brand_name" in row and pd.notna(row["brand_name"]):
                    parts.append(f"Brand: {row['brand_name']}")
                if "style" in row and pd.notna(row["style"]):
                    parts.append(f"Style: {row['style']}")
                if "by_room" in row and pd.notna(row["by_room"]):
                    parts.append(f"Rooms: {row['by_room']}")
                if "mrp" in row and pd.notna(row["mrp"]):
                    parts.append(f"Price: {row['mrp']}")
                if "discounted_price" in row and pd.notna(row["discounted_price"]):
                    parts.append(f"Discounted Price: {row['discounted_price']}")
                if "url" in row and pd.notna(row["url"]):
                    parts.append(f"Product URL: {row['url']}")
                if "warranty" in row and pd.notna(row["warranty"]):
                    parts.append(f"Warranty: {row['warranty']}")

                doc_content = " | ".join(parts)
                # Normalize product id
                prod_id = str(
                    row.get("id")
                    or row.get("product_id")
                    or row.get("productId")
                    or row.get("sku")
                    or row.get("code")
                    or ""
                ).strip()
                # Extract rooms
                rooms_list = []
                if "by_room" in row and pd.notna(row["by_room"]):
                    rooms_str = str(row["by_room"]).lower()
                    rooms_list = [r.strip() for r in rooms_str.split(",")]
                meta = {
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
                    "priority": 1,
                    "rooms": rooms_list,  # Add rooms to metadata
                }
                if prod_id:
                    meta["product_id"] = prod_id

                all_product_docs.append(
                    Document(page_content=doc_content, metadata=meta)
                )

    print(
        f"📦 Total product documents for products-only index: {len(all_product_docs)}"
    )
    # Persist catalog lexicon from products-only docs as well
    try:
        _save_catalog_lexicon(all_product_docs)
    except Exception as e:
        print(f"⚠️ Failed to save catalog lexicon (products-only): {e}")

    if not all_product_docs:
        print("⚠️ No product docs to index; aborting products-only build")
        return

    if OPENAI_API_KEY is None:
        raise ValueError(
            "Missing OpenAI API Key. Please set OPENAI_API_KEY in your environment."
        )

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Products are typically fewer and shorter; increase batch size to reduce calls
    products_target_calls = 20  # Aim to finish in ~20 calls or fewer
    if len(all_product_docs) == 0:
        print("⚠️ No product docs to embed.")
        return
    products_batch_size = max(
        32, math.ceil(len(all_product_docs) / products_target_calls)
    )
    # Cap the batch size to avoid overly large requests
    products_batch_size = min(products_batch_size, 256)
    print(
        f"🔧 Products embedding plan: {len(all_product_docs)} docs, batch={products_batch_size}, expected calls≈{math.ceil(len(all_product_docs)/products_batch_size)}"
    )

    vectorstore = create_embeddings_in_batches(
        all_product_docs, embeddings, products_batch_size
    )
    vectorstore.save_local(PRODUCTS_INDEX_DIR)
    print(f"✅ Products FAISS index saved to {PRODUCTS_INDEX_DIR}")


if __name__ == "__main__":
    print("🔧 Building Separate Indices for Products and Blogs...")
    print("=" * 60)

    # Build products index first
    print("\n1️⃣ BUILDING PRODUCTS INDEX")
    print("-" * 30)
    build_products_faiss_index()

    # Build blogs index second
    print("\n2️⃣ BUILDING BLOGS INDEX")
    print("-" * 30)
    build_blogs_faiss_index()

    print("\n" + "=" * 60)
    print("✅ ALL INDICES BUILT SUCCESSFULLY!")
    print("📦 Products: data_source/faiss_products/")
    print("📚 Blogs: data_source/faiss_blogs/")
    print("=" * 60)
