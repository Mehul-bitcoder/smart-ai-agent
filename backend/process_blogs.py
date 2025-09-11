#!/usr/bin/env python3
"""
Blog Processing Script
Processes and cleans all existing blogs using the BlogPurifier system
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import logging

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from blog_purifier import BlogPurifier


class BlogProcessor:
    """Process and clean existing blogs"""

    def __init__(self):
        self.purifier = BlogPurifier()
        self.logger = self._setup_logging()

    def _setup_logging(self) -> logging.Logger:
        """Setup logging"""
        logger = logging.getLogger("BlogProcessor")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def load_existing_blogs(self, data_dir: str = "data_source") -> List[Dict]:
        """Load existing blogs from data source"""
        try:
            self.logger.info(f"[PROCESSOR] Loading blogs from {data_dir}")

            blogs = []
            data_path = Path(data_dir)

            if not data_path.exists():
                self.logger.error(
                    f"[PROCESSOR] Data directory {data_dir} does not exist"
                )
                return []

            # Look for blog files in various formats
            blog_files = []

            # Check for JSON files
            json_files = list(data_path.rglob("*.json"))
            blog_files.extend(json_files)

            # Check for text files
            txt_files = list(data_path.rglob("*.txt"))
            blog_files.extend(txt_files)

            # Check for specific blog directories
            blog_dirs = [
                d
                for d in data_path.iterdir()
                if d.is_dir() and "blog" in d.name.lower()
            ]
            for blog_dir in blog_dirs:
                blog_files.extend(blog_dir.rglob("*"))

            self.logger.info(
                f"[PROCESSOR] Found {len(blog_files)} potential blog files"
            )

            # Load blogs from files
            for file_path in blog_files:
                try:
                    if file_path.suffix.lower() == ".json":
                        with open(file_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                blogs.extend(data)
                            elif isinstance(data, dict):
                                blogs.append(data)
                    elif file_path.suffix.lower() == ".txt":
                        with open(file_path, "r", encoding="utf-8") as f:
                            content = f.read()
                            blogs.append(
                                {
                                    "id": file_path.stem,
                                    "title": file_path.stem,
                                    "content": content,
                                    "url": "",
                                    "metadata": {},
                                }
                            )
                except Exception as e:
                    self.logger.warning(f"[PROCESSOR] Error loading {file_path}: {e}")
                    continue

            self.logger.info(f"[PROCESSOR] Successfully loaded {len(blogs)} blogs")
            return blogs

        except Exception as e:
            self.logger.error(f"[PROCESSOR] Error loading blogs: {e}")
            return []

    def extract_blogs_from_faiss_index(
        self, index_path: str = "data_source/faiss_index"
    ) -> List[Dict]:
        """Extract blogs from existing FAISS index"""
        try:
            self.logger.info(
                f"[PROCESSOR] Extracting blogs from FAISS index at {index_path}"
            )

            # This is a placeholder - you'll need to implement based on your FAISS setup
            # The actual implementation depends on how your blogs are stored in the index

            blogs = []
            index_path = Path(index_path)

            if not index_path.exists():
                self.logger.warning(
                    f"[PROCESSOR] FAISS index not found at {index_path}"
                )
                return []

            # Look for metadata files that might contain blog information
            metadata_files = list(index_path.rglob("*metadata*.json"))

            for metadata_file in metadata_files:
                try:
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            blogs.extend(data)
                        elif isinstance(data, dict):
                            blogs.append(data)
                except Exception as e:
                    self.logger.warning(
                        f"[PROCESSOR] Error loading metadata from {metadata_file}: {e}"
                    )
                    continue

            self.logger.info(
                f"[PROCESSOR] Extracted {len(blogs)} blogs from FAISS index"
            )
            return blogs

        except Exception as e:
            self.logger.error(f"[PROCESSOR] Error extracting from FAISS index: {e}")
            return []

    def create_sample_blogs(self) -> List[Dict]:
        """Create sample blogs for testing if no existing blogs found"""
        self.logger.info("[PROCESSOR] Creating sample blogs for testing")

        sample_blogs = [
            {
                "id": "teenage_bedroom_ideas",
                "title": "Beautifulhomes Asianpaints Com Blogs Teenage-Bedroom-Theme-Ideas.Html",
                "content": """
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
                """,
                "url": "https://www.beautifulhomes.asianpaints.com/blogs/teenage-bedroom-theme-ideas.html",
                "metadata": {},
            },
            {
                "id": "kitchen_design_tips",
                "title": "Beautifulhomes Asianpaints Com Blogs Kitchen-Design-Ideas.Html",
                "content": """
                No Title Source URL: https://www.beautifulhomes.asianpaints.com/blogs/kitchen-design-ideas.html Scraped on: 2025-08-12 15:30:53 Home Interior Design Blogs & Tips Kitchen design ideas
                
                The kitchen is the heart of the home, and its design should reflect both functionality and style. Here are some essential tips for creating the perfect kitchen.
                
                • Plan Your Layout
                Consider the work triangle between sink, stove, and refrigerator for optimal efficiency.
                
                • Choose the Right Materials
                Select durable materials that can withstand daily wear and tear while maintaining their beauty.
                
                • Lighting is Key
                Combine ambient, task, and accent lighting to create a well-lit and inviting space.
                
                Modern Kitchen Trends
                • Open Shelving
                • Smart Appliances
                • Sustainable Materials
                • Bold Backsplashes
                • Mixed Metals
                """,
                "url": "https://www.beautifulhomes.asianpaints.com/blogs/kitchen-design-ideas.html",
                "metadata": {},
            },
        ]

        return sample_blogs

    def process_all_blogs(self, output_dir: str = "cleaned_blogs") -> Dict:
        """Process all blogs and save cleaned versions"""
        try:
            self.logger.info("[PROCESSOR] Starting blog processing pipeline")

            # Try to load existing blogs
            blogs = self.load_existing_blogs()

            # If no blogs found, try FAISS index
            if not blogs:
                blogs = self.extract_blogs_from_faiss_index()

            # If still no blogs, create sample ones for testing
            if not blogs:
                self.logger.warning(
                    "[PROCESSOR] No existing blogs found, creating sample blogs for testing"
                )
                blogs = self.create_sample_blogs()

            self.logger.info(f"[PROCESSOR] Processing {len(blogs)} blogs")

            # Clean all blogs
            cleaned_blogs, stats = self.purifier.batch_clean_blogs(blogs)

            # Create output directory
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            # Save cleaned blogs
            cleaned_blogs_path = output_path / "cleaned_blogs.json"
            self.purifier.save_cleaned_blogs(cleaned_blogs, str(cleaned_blogs_path))

            # Generate quality report
            report_path = output_path / "quality_report.json"
            self.purifier.generate_quality_report(stats, str(report_path))

            # Save high-quality blogs separately
            high_quality_blogs = [
                b for b in cleaned_blogs if b.get("quality_score", 0) >= 7
            ]
            if high_quality_blogs:
                high_quality_path = output_path / "high_quality_blogs.json"
                self.purifier.save_cleaned_blogs(
                    high_quality_blogs, str(high_quality_path)
                )
                self.logger.info(
                    f"[PROCESSOR] Saved {len(high_quality_blogs)} high-quality blogs"
                )

            # Save medium-quality blogs
            medium_quality_blogs = [
                b for b in cleaned_blogs if 4 <= b.get("quality_score", 0) < 7
            ]
            if medium_quality_blogs:
                medium_quality_path = output_path / "medium_quality_blogs.json"
                self.purifier.save_cleaned_blogs(
                    medium_quality_blogs, str(medium_quality_path)
                )
                self.logger.info(
                    f"[PROCESSOR] Saved {len(medium_quality_blogs)} medium-quality blogs"
                )

            # Print summary
            self._print_summary(stats, output_dir)

            return {
                "success": True,
                "total_blogs": stats["total_blogs"],
                "cleaned_blogs": len(cleaned_blogs),
                "high_quality": len(high_quality_blogs),
                "medium_quality": len(medium_quality_blogs),
                "output_directory": output_dir,
            }

        except Exception as e:
            self.logger.error(f"[PROCESSOR] Error in blog processing: {e}")
            return {"success": False, "error": str(e)}

    def _print_summary(self, stats: Dict, output_dir: str):
        """Print a summary of the processing results"""
        print("\n" + "=" * 60)
        print("BLOG PROCESSING SUMMARY")
        print("=" * 60)
        print(f"Total blogs processed: {stats['total_blogs']}")
        print(f"Successfully cleaned: {stats['successfully_cleaned']}")
        print(f"Failed cleaning: {stats['failed_cleaning']}")
        print(
            f"Success rate: {(stats['successfully_cleaned'] / stats['total_blogs'] * 100):.1f}%"
        )
        print()
        print("Quality Distribution:")
        print(f"  High quality (7-10): {stats['high_quality']} blogs")
        print(f"  Medium quality (4-6): {stats['medium_quality']} blogs")
        print(f"  Low quality (0-3): {stats['low_quality']} blogs")
        print()
        print(f"Average quality score: {stats['avg_quality_score']:.2f}/10")
        print(f"Total word count: {stats['total_word_count']:,}")
        print(
            f"Average words per blog: {stats['total_word_count'] / stats['successfully_cleaned']:.0f}"
        )
        print()
        print(f"Output saved to: {output_dir}/")
        print("=" * 60)


def main():
    """Main function to run the blog processor"""
    print("🚀 Starting Blog Processing Pipeline...")

    processor = BlogProcessor()

    # Process all blogs
    result = processor.process_all_blogs()

    if result["success"]:
        print(f"\n✅ Blog processing completed successfully!")
        print(f"📁 Check the 'cleaned_blogs' directory for results")
    else:
        print(f"\n❌ Blog processing failed: {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
