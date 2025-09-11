#!/usr/bin/env python3
"""
Blog Content Purification System
Cleans and structures raw scraped blog content for better search and user experience
"""

import re
import json
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime


class BlogPurifier:
    """Clean and structure raw blog content"""

    def __init__(self):
        self.logger = self._setup_logging()

        # Patterns to remove from scraped content
        self.cleaning_patterns = [
            r"No Title Source URL:.*?Scraped on:.*?Home Interior Design Blogs & Tips",
            r"Scraped on: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
            r"Source URL: https?://[^\s]+",
            r"Beautifulhomes Asianpaints Com Blogs",
            r"Asianpaints Com Blogs",
            r"\.Html?$",
            r"Home Interior Design Blogs & Tips",
            r"Close\s*Share Article",
            r"Copylink\s*Book Free Site Visit",
            r"Get started with Beautiful Homes by Asian Paints",
            r"Leave your information and we will call you",
            r"Full Name.*?Mobile Number.*?Pincode.*?Email ID",
            r"By proceeding.*?calls, sms, or e-mail",
            r"Submit\s*Thank You",
            r"We value your interest in Asian Paints",
            r"Tell us more and you may qualify for",
            r"Get a special appointment",
            r"Please select your design requirement",
            r"What's the condition of your home/space",
            r"Will you be living in your space during the renovation",
            r"What's the status of your home possession",
            r"Let us know the number of rooms for interiors",
            r"Is your interior design budget over 4 lakhs",
            r"Book next available appointment slots",
            r"Schedule Appointment",
            r"Something went wrong",
            r"We were unable to receive your details",
            r"Appointment Scheduled",
            r"Thank you for giving an opportunity",
            r"Discover your style",
            r"Get an instant mood board",
            r"Take a quiz and discover your design style",
            r"Similar Articles",
            r"Subscribe to our newsletter",
            r"Connect with us",
            r"Category Name.*?Category Links",
            r"Copyright.*?All rights reserved",
            r"Privacy Policy.*?Terms of service",
            r"Share Article",
            r"Book Free Site Visit",
        ]

        # Keywords that indicate good content
        self.content_indicators = [
            "bedroom",
            "kitchen",
            "living room",
            "bathroom",
            "design",
            "ideas",
            "tips",
            "decor",
            "furniture",
            "lighting",
            "color",
            "style",
            "modern",
            "traditional",
            "contemporary",
            "vintage",
            "minimalist",
            "bohemian",
            "scandinavian",
            "how to",
            "guide",
            "inspiration",
            "trends",
            "budget",
            "renovation",
        ]

        # Section markers that indicate structured content
        self.section_markers = [
            "•",
            "Tips",
            "Ideas",
            "Design",
            "How to",
            "Guide",
            "Inspiration",
            "Trends",
            "Budget",
            "Renovation",
            "Before",
            "After",
            "Step",
            "1.",
            "2.",
            "3.",
            "First",
            "Second",
            "Third",
            "Finally",
        ]

    def _setup_logging(self) -> logging.Logger:
        """Setup logging for the purifier"""
        logger = logging.getLogger("BlogPurifier")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def clean_blog_content(self, raw_content: str, blog_id: str = "unknown") -> Dict:
        """Clean and structure blog content"""
        try:
            self.logger.info(f"[PURIFIER] Cleaning blog {blog_id}")

            # Remove scraped metadata and unwanted content
            clean_content = raw_content
            for pattern in self.cleaning_patterns:
                clean_content = re.sub(
                    pattern, "", clean_content, flags=re.IGNORECASE | re.DOTALL
                )

            # Clean up extra whitespace and newlines
            clean_content = re.sub(r"\n\s*\n", "\n\n", clean_content)
            clean_content = re.sub(r"\s+", " ", clean_content)
            clean_content = clean_content.strip()

            # Split into lines for processing
            lines = clean_content.split("\n")
            clean_lines = [
                line.strip()
                for line in lines
                if line.strip() and len(line.strip()) > 10
            ]

            # Extract structured content
            title = self.extract_title(clean_lines, blog_id)
            content = self.extract_content(clean_lines)
            sections = self.extract_sections(content)
            key_points = self.extract_key_points(content)

            # Quality assessment
            quality_score = self.assess_content_quality(
                title, content, sections, key_points
            )

            result = {
                "blog_id": blog_id,
                "clean_title": title,
                "clean_content": content,
                "sections": sections,
                "key_points": key_points,
                "word_count": len(content.split()),
                "quality_score": quality_score,
                "has_structured_content": len(sections) > 0,
                "cleaning_timestamp": datetime.now().isoformat(),
            }

            self.logger.info(
                f"[PURIFIER] Blog {blog_id} cleaned successfully. Quality: {quality_score}/10"
            )
            return result

        except Exception as e:
            self.logger.error(f"[PURIFIER] Error cleaning blog {blog_id}: {e}")
            return {
                "blog_id": blog_id,
                "clean_title": "Error in content",
                "clean_content": "",
                "sections": [],
                "key_points": [],
                "word_count": 0,
                "quality_score": 0,
                "has_structured_content": False,
                "cleaning_timestamp": datetime.now().isoformat(),
                "error": str(e),
            }

    def extract_title(self, lines: List[str], blog_id: str) -> str:
        """Extract the actual blog title"""
        try:
            # Look for lines that contain design-related keywords
            for line in lines[:10]:  # Check first 10 lines
                line_lower = line.lower()
                if any(keyword in line_lower for keyword in self.content_indicators):
                    # Clean up the title
                    title = line.strip()
                    title = re.sub(r"[^\w\s\-&]", "", title)  # Remove special chars
                    title = title.replace("  ", " ").strip()

                    if len(title) > 10 and len(title) < 100:
                        return title

            # Fallback: try to extract from blog_id
            if "bedroom" in blog_id.lower():
                return "Bedroom Design Ideas & Tips"
            elif "kitchen" in blog_id.lower():
                return "Kitchen Design Ideas & Tips"
            elif "living" in blog_id.lower():
                return "Living Room Design Ideas & Tips"
            else:
                return "Home Design Tips & Ideas"

        except Exception as e:
            self.logger.warning(f"[PURIFIER] Error extracting title for {blog_id}: {e}")
            return "Design Tips & Ideas"

    def extract_content(self, lines: List[str]) -> str:
        """Extract the main blog content"""
        try:
            content_start = 0

            # Find where actual content begins
            for i, line in enumerate(lines):
                line_lower = line.lower()
                if any(keyword in line_lower for keyword in self.content_indicators):
                    content_start = i
                    break

            # Extract content from that point
            content_lines = lines[content_start:]

            # Filter out lines that are too short or look like navigation
            filtered_lines = []
            for line in content_lines:
                line = line.strip()
                if (
                    len(line) > 20
                    and not line.startswith("http")
                    and not line.startswith("www")
                    and not re.match(r"^\d+$", line)
                    and not line.startswith("Category")
                    and not line.startswith("Support")
                ):
                    filtered_lines.append(line)

            return "\n\n".join(filtered_lines)

        except Exception as e:
            self.logger.warning(f"[PURIFIER] Error extracting content: {e}")
            return ""

    def extract_sections(self, content: str) -> List[Dict]:
        """Extract structured sections from content"""
        try:
            sections = []
            lines = content.split("\n")

            current_section = None
            current_content = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check if this line is a section header
                if self.is_section_header(line):
                    # Save previous section if exists
                    if current_section and current_content:
                        sections.append(
                            {
                                "title": current_section,
                                "content": "\n".join(current_content).strip(),
                            }
                        )

                    # Start new section
                    current_section = line
                    current_content = []
                else:
                    # Add content to current section
                    if current_section:
                        current_content.append(line)

            # Add the last section
            if current_section and current_content:
                sections.append(
                    {
                        "title": current_section,
                        "content": "\n".join(current_content).strip(),
                    }
                )

            return sections

        except Exception as e:
            self.logger.warning(f"[PURIFIER] Error extracting sections: {e}")
            return []

    def is_section_header(self, line: str) -> bool:
        """Check if a line is a section header"""
        line_lower = line.lower()

        # Check for bullet points
        if line.startswith("•") or line.startswith("-"):
            return True

        # Check for numbered lists
        if re.match(r"^\d+\.", line):
            return True

        # Check for common section markers
        if any(marker.lower() in line_lower for marker in self.section_markers):
            return True

        # Check for all caps lines (likely headers)
        if line.isupper() and len(line) > 5 and len(line) < 50:
            return True

        return False

    def extract_key_points(self, content: str) -> List[str]:
        """Extract key points from content"""
        try:
            key_points = []
            lines = content.split("\n")

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Look for bullet points and numbered items
                if (
                    line.startswith("•")
                    or line.startswith("-")
                    or re.match(r"^\d+\.", line)
                ):

                    # Clean up the point
                    point = re.sub(r"^[•\-\d\.\s]+", "", line).strip()
                    if len(point) > 10 and len(point) < 200:
                        key_points.append(point)

                # Look for lines that start with action words
                elif any(
                    line.lower().startswith(word)
                    for word in ["try", "use", "add", "create", "build", "install"]
                ):
                    if len(line) > 10 and len(line) < 200:
                        key_points.append(line)

            return key_points[:10]  # Limit to 10 key points

        except Exception as e:
            self.logger.warning(f"[PURIFIER] Error extracting key points: {e}")
            return []

    def assess_content_quality(
        self, title: str, content: str, sections: List, key_points: List
    ) -> int:
        """Assess the quality of cleaned content (0-10 scale)"""
        try:
            score = 0

            # Title quality (0-2 points)
            if title and len(title) > 10 and len(title) < 100:
                score += 2

            # Content length (0-2 points)
            if content and len(content) > 500:
                score += 2
            elif content and len(content) > 200:
                score += 1

            # Structured content (0-3 points)
            if len(sections) > 0:
                score += 3
            elif len(sections) > 2:
                score += 2

            # Key points (0-2 points)
            if len(key_points) > 0:
                score += 2
            elif len(key_points) > 3:
                score += 1

            # Content relevance (0-1 point)
            if any(keyword in content.lower() for keyword in self.content_indicators):
                score += 1

            return min(score, 10)

        except Exception as e:
            self.logger.warning(f"[PURIFIER] Error assessing quality: {e}")
            return 0

    def batch_clean_blogs(self, blogs: List[Dict]) -> Tuple[List[Dict], Dict]:
        """Clean multiple blogs in batch"""
        try:
            self.logger.info(
                f"[PURIFIER] Starting batch cleaning of {len(blogs)} blogs"
            )

            cleaned_blogs = []
            stats = {
                "total_blogs": len(blogs),
                "successfully_cleaned": 0,
                "failed_cleaning": 0,
                "high_quality": 0,  # Quality score 7-10
                "medium_quality": 0,  # Quality score 4-6
                "low_quality": 0,  # Quality score 0-3
                "total_word_count": 0,
                "avg_quality_score": 0,
            }

            for i, blog in enumerate(blogs):
                try:
                    blog_id = blog.get("id", f"blog_{i}")
                    raw_content = blog.get("content", blog.get("raw_content", ""))

                    if not raw_content:
                        stats["failed_cleaning"] += 1
                        continue

                    # Clean the blog
                    cleaned = self.clean_blog_content(raw_content, blog_id)

                    # Add original blog info
                    cleaned.update(
                        {
                            "original_title": blog.get("title", ""),
                            "original_url": blog.get("url", ""),
                            "original_metadata": blog.get("metadata", {}),
                        }
                    )

                    cleaned_blogs.append(cleaned)
                    stats["successfully_cleaned"] += 1

                    # Update quality statistics
                    quality = cleaned.get("quality_score", 0)
                    if quality >= 7:
                        stats["high_quality"] += 1
                    elif quality >= 4:
                        stats["medium_quality"] += 1
                    else:
                        stats["low_quality"] += 1

                    stats["total_word_count"] += cleaned.get("word_count", 0)

                    # Progress logging
                    if (i + 1) % 100 == 0:
                        self.logger.info(
                            f"[PURIFIER] Processed {i + 1}/{len(blogs)} blogs"
                        )

                except Exception as e:
                    self.logger.error(f"[PURIFIER] Error processing blog {i}: {e}")
                    stats["failed_cleaning"] += 1

            # Calculate averages
            if stats["successfully_cleaned"] > 0:
                stats["avg_quality_score"] = (
                    sum(b.get("quality_score", 0) for b in cleaned_blogs)
                    / stats["successfully_cleaned"]
                )

            self.logger.info(f"[PURIFIER] Batch cleaning completed. Stats: {stats}")
            return cleaned_blogs, stats

        except Exception as e:
            self.logger.error(f"[PURIFIER] Error in batch cleaning: {e}")
            return [], {}

    def save_cleaned_blogs(self, cleaned_blogs: List[Dict], output_path: str):
        """Save cleaned blogs to file"""
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(cleaned_blogs, f, indent=2, ensure_ascii=False)

            self.logger.info(
                f"[PURIFIER] Saved {len(cleaned_blogs)} cleaned blogs to {output_path}"
            )

        except Exception as e:
            self.logger.error(f"[PURIFIER] Error saving cleaned blogs: {e}")

    def generate_quality_report(self, stats: Dict, output_path: str):
        """Generate a quality report"""
        try:
            report = {
                "timestamp": datetime.now().isoformat(),
                "summary": {
                    "total_blogs_processed": stats["total_blogs"],
                    "successfully_cleaned": stats["successfully_cleaned"],
                    "cleaning_success_rate": f"{(stats['successfully_cleaned'] / stats['total_blogs'] * 100):.1f}%",
                    "failed_cleaning": stats["failed_cleaning"],
                },
                "quality_distribution": {
                    "high_quality": (
                        f"{(stats['high_quality'] / stats['successfully_cleaned'] * 100):.1f}%"
                        if stats["successfully_cleaned"] > 0
                        else "0%"
                    ),
                    "medium_quality": (
                        f"{(stats['medium_quality'] / stats['successfully_cleaned'] * 100):.1f}%"
                        if stats["successfully_cleaned"] > 0
                        else "0%"
                    ),
                    "low_quality": (
                        f"{(stats['low_quality'] / stats['successfully_cleaned'] * 100):.1f}%"
                        if stats["successfully_cleaned"] > 0
                        else "0%"
                    ),
                },
                "content_metrics": {
                    "total_word_count": stats["total_word_count"],
                    "average_quality_score": f"{stats['avg_quality_score']:.2f}/10",
                    "average_words_per_blog": (
                        f"{stats['total_word_count'] / stats['successfully_cleaned']:.0f}"
                        if stats["successfully_cleaned"] > 0
                        else "0"
                    ),
                },
            }

            report_file = Path(output_path)
            report_file.parent.mkdir(parents=True, exist_ok=True)

            with open(report_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            self.logger.info(f"[PURIFIER] Quality report saved to {output_path}")

        except Exception as e:
            self.logger.error(f"[PURIFIER] Error generating quality report: {e}")


if __name__ == "__main__":
    # Test the purifier
    purifier = BlogPurifier()

    # Sample test content
    test_content = """
    No Title Source URL: https://www.beautifulhomes.asianpaints.com/blogs/teenage-bedroom-theme-ideas.html Scraped on: 2025-08-12 16:30:53 Home Interior Design Blogs & Tips Teenage bedroom theme ideas
    
    Whether you're a teen excited to revamp your space or a parent looking for inspiration, you'll find themes that cater to all kinds of styles and personalities.
    
    • Create a Lounge Zone
    A lounge zone is essential in any teenage bedroom, providing a place for relaxation and socialising.
    
    • Build an Alcove Bed
    An alcove bed not only maximises space but also adds a cosy retreat for your teen to unwind.
    
    Teenage Guys Room Ideas
    • Try Dynamic Striped Walls
    • Go for a Tonal Grey Look
    • Add Vintage Style
    """

    cleaned = purifier.clean_blog_content(test_content, "test_blog")
    print("Cleaned Blog:")
    print(json.dumps(cleaned, indent=2))
