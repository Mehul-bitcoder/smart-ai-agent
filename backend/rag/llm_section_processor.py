"""
LLM-based Section Processing for Enhanced Retrieval

This module implements section-aware embedding with LLM summaries:
- Split blogs by H2/H3 headers
- Generate semantic summaries with audience/room/topic/purpose
- Detect navigation/boilerplate content
- Prepare dual embeddings (text + summary)
"""

import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


@dataclass
class SectionSummary:
    """Structured summary for a blog section."""

    audience: str  # e.g., "teenagers", "kids", "adults", "families"
    room: str  # e.g., "bedroom", "living room", "kitchen"
    topic: str  # e.g., "decor ideas", "organization tips", "color schemes"
    purpose: str  # e.g., "inspiration", "how-to guide", "product recommendations"
    summary_text: str  # 1-2 line semantic summary
    is_navigation_or_boilerplate: bool  # LLM-determined navigation/boilerplate flag


@dataclass
class ProcessedSection:
    """A processed blog section with metadata."""

    section_title: str
    section_content: str
    section_index: int
    summary: SectionSummary
    embedding_text: str  # "[H1] — [Section Title] · Summary · Cleaned section text"


class LLMSectionProcessor:
    """Processes blog content into semantically rich sections using LLM analysis."""

    def __init__(self, openai_api_key: str = None):
        """Initialize the LLM section processor."""
        if not openai_api_key:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # Cost-effective model for analysis
            temperature=0.1,  # Low temperature for consistent analysis
            openai_api_key=openai_api_key,
        )

        # System prompt for section analysis
        self.section_analysis_prompt = """You are an expert content analyzer for interior design blogs. 

For each blog section, extract these facets in JSON format:
{
  "audience": "primary target audience (e.g., teenagers, kids, adults, families, couples, etc.)",
  "room": "main room type discussed (e.g., bedroom, living room, kitchen, bathroom, etc.)",
  "topic": "core topic/subject (e.g., decor ideas, organization tips, color schemes, furniture selection, etc.)",
  "purpose": "content purpose (e.g., inspiration, how-to guide, product recommendations, tips, etc.)",
  "summary_text": "1-2 line semantic summary capturing the essence",
  "is_navigation_or_boilerplate": "boolean - true if this is navigation, menu, footer, or boilerplate content"
}

Guidelines:
- Be specific but concise in facet extraction
- For audience: infer from content context, room type, and style preferences
- For room: extract the primary room being discussed
- For topic: focus on the main subject matter
- For purpose: categorize the content's intent
- For summary_text: create a clear, searchable summary
- For is_navigation_or_boilerplate: identify non-content sections like menus, footers, author bios, related links

Respond ONLY with valid JSON. No additional text."""

    def split_blog_by_headers(
        self, content: str, title: str
    ) -> List[Tuple[str, str, int]]:
        """
        Split blog content by H2/H3 headers.

        Args:
            content: Full blog content
            title: Blog title (H1)

        Returns:
            List of (section_title, section_content, section_index) tuples
        """
        # Split by H2 (##) and H3 (###) headers
        sections = []

        # Find all header patterns
        header_pattern = r"^(#{2,3})\s*(.+?)$"
        lines = content.split("\n")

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

        # If no sections found (no headers), treat entire content as one section
        if not sections:
            sections.append(("", content.strip(), 0))

        return sections

    def analyze_section_with_llm(
        self, section_title: str, section_content: str, blog_title: str
    ) -> SectionSummary:
        """
        Use LLM to analyze a section and extract semantic facets.

        Args:
            section_title: The section header
            section_content: The section content
            blog_title: The overall blog title for context

        Returns:
            SectionSummary with extracted facets
        """
        # Prepare the content for analysis
        analysis_text = f"""
Blog Title: {blog_title}
Section Title: {section_title}
Section Content: {section_content[:2000]}...
""".strip()

        try:
            # Get LLM analysis
            messages = [
                SystemMessage(content=self.section_analysis_prompt),
                HumanMessage(content=analysis_text),
            ]

            response = self.llm.invoke(messages)
            analysis_json = response.content.strip()

            # Parse JSON response
            analysis = json.loads(analysis_json)

            return SectionSummary(
                audience=analysis.get("audience", "general"),
                room=analysis.get("room", "general"),
                topic=analysis.get("topic", "interior design"),
                purpose=analysis.get("purpose", "information"),
                summary_text=analysis.get(
                    "summary_text", f"Content about {section_title}"
                ),
                is_navigation_or_boilerplate=analysis.get(
                    "is_navigation_or_boilerplate", False
                ),
            )

        except Exception as e:
            logger.warning(f"LLM analysis failed for section '{section_title}': {e}")
            # Return conservative fallback
            return SectionSummary(
                audience="general",
                room="general",
                topic="interior design",
                purpose="information",
                summary_text=f"Interior design content about {section_title or 'home decoration'}",
                is_navigation_or_boilerplate=False,
            )

    def process_blog_into_sections(
        self, blog_content: str, blog_title: str, blog_metadata: Dict[str, Any]
    ) -> List[ProcessedSection]:
        """
        Process a complete blog into semantically analyzed sections.

        Args:
            blog_content: Full blog content
            blog_title: Blog title
            blog_metadata: Original blog metadata

        Returns:
            List of ProcessedSection objects
        """
        # Split into sections
        raw_sections = self.split_blog_by_headers(blog_content, blog_title)

        processed_sections = []

        for section_title, section_content, section_index in raw_sections:
            # Get LLM analysis
            summary = self.analyze_section_with_llm(
                section_title, section_content, blog_title
            )

            # Create embedding text in the specified format:
            # "[H1] — [Section Title] · Summary · Cleaned section text"
            embedding_text = f"{blog_title} — {section_title} · {summary.summary_text} · {section_content}"

            processed_section = ProcessedSection(
                section_title=section_title,
                section_content=section_content,
                section_index=section_index,
                summary=summary,
                embedding_text=embedding_text,
            )

            processed_sections.append(processed_section)

        return processed_sections

    def create_section_documents(
        self, processed_sections: List[ProcessedSection], base_metadata: Dict[str, Any]
    ) -> List[Document]:
        """
        Convert processed sections into LangChain Document objects.

        Args:
            processed_sections: List of processed sections
            base_metadata: Base metadata from original blog

        Returns:
            List of Document objects for indexing
        """
        documents = []

        for section in processed_sections:
            # Create enhanced metadata
            section_metadata = base_metadata.copy()
            section_metadata.update(
                {
                    "section_title": section.section_title,
                    "section_index": section.section_index,
                    "audience": section.summary.audience,
                    "room": section.summary.room,
                    "topic": section.summary.topic,
                    "purpose": section.summary.purpose,
                    "summary_text": section.summary.summary_text,
                    "is_navigation_or_boilerplate": section.summary.is_navigation_or_boilerplate,
                    "content_type": "blog_section",  # Distinguish from whole-blog docs
                }
            )

            # Create document with embedding text as content
            doc = Document(
                page_content=section.embedding_text, metadata=section_metadata
            )

            documents.append(doc)

        return documents

    def process_single_blog_file(self, blog_file_path: str) -> List[Document]:
        """
        Process a single blog file into section documents.

        Args:
            blog_file_path: Path to the blog markdown file

        Returns:
            List of section documents ready for indexing
        """
        try:
            # Read blog content
            with open(blog_file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Extract title and create base metadata
            filename = os.path.basename(blog_file_path)
            title = filename.replace(".md", "").replace("_", " ").title()

            # Clean up long prefixes from scraped filenames
            title = title.replace("Beautifulhomes Asianpaints Com Blogs ", "")
            title = re.sub(
                r"^[A-Za-z0-9\s]+Html\s*", "", title
            )  # Remove .html remnants

            base_metadata = {
                "content_type": "blog",
                "filename": filename,
                "title": title,
                "file_path": blog_file_path,
                "priority": 2,
                "source": "beautifulhomes_asianpaints_com",
                "url": f"/blog/{filename}",
            }

            # Process into sections
            processed_sections = self.process_blog_into_sections(
                content, title, base_metadata
            )

            # Convert to documents
            section_documents = self.create_section_documents(
                processed_sections, base_metadata
            )

            logger.info(
                f"Processed {blog_file_path} into {len(section_documents)} sections"
            )
            return section_documents

        except Exception as e:
            logger.error(f"Error processing blog file {blog_file_path}: {e}")
            return []

    def process_blog_batch(
        self, blog_files: List[str], max_files: Optional[int] = None
    ) -> List[Document]:
        """
        Process a batch of blog files into section documents.

        Args:
            blog_files: List of blog file paths
            max_files: Optional limit on number of files to process

        Returns:
            List of all section documents from the batch
        """
        if max_files:
            blog_files = blog_files[:max_files]

        all_documents = []

        for i, blog_file in enumerate(blog_files):
            logger.info(
                f"Processing blog {i+1}/{len(blog_files)}: {os.path.basename(blog_file)}"
            )

            section_docs = self.process_single_blog_file(blog_file)
            all_documents.extend(section_docs)

            # Log progress
            if (i + 1) % 10 == 0:
                logger.info(
                    f"Progress: {i+1}/{len(blog_files)} blogs processed, {len(all_documents)} sections created"
                )

        logger.info(
            f"Batch processing complete: {len(blog_files)} blogs -> {len(all_documents)} section documents"
        )
        return all_documents


# Utility function for backward compatibility
def process_blogs_with_llm_sections(
    blogs_dir: str, openai_api_key: str = None, max_files: int = None
) -> List[Document]:
    """
    Main entry point for processing blogs into LLM-analyzed sections.

    Args:
        blogs_dir: Directory containing blog markdown files
        openai_api_key: OpenAI API key
        max_files: Optional limit on files to process

    Returns:
        List of section documents ready for embedding and indexing
    """
    from glob import glob

    if not os.path.exists(blogs_dir):
        logger.error(f"Blogs directory not found: {blogs_dir}")
        return []

    # Get blog files
    blog_files = glob(os.path.join(blogs_dir, "*.md"))
    if not blog_files:
        logger.warning(f"No blog files found in {blogs_dir}")
        return []

    logger.info(f"Found {len(blog_files)} blog files to process")

    # Initialize processor
    processor = LLMSectionProcessor(openai_api_key)

    # Process batch
    return processor.process_blog_batch(blog_files, max_files)
