import pandas as pd

# from langchain.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAIEmbeddings

# from langchain.vectorstores import FAISS
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document
import os
from glob import glob
from pydantic import SecretStr
import json


class ExcelRetriever:
    def __init__(self, data_dir: str, openai_api_key: str):
        self.data_dir = data_dir
        self.openai_api_key = openai_api_key
        self.index_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data_source", "faiss_index"
        )
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.store_path = os.path.join(self.index_dir, "index.pkl")
        self.category_summary_path = os.path.join(
            self.index_dir, "category_summary.json"
        )

        print("Looking for FAISS index at:", self.index_path)
        self.retriever = self._load_retriever()
        self.categories = self._load_categories()
        self.product_type_mappings = self._load_product_type_mappings()

    def _load_retriever(self):
        embeddings = OpenAIEmbeddings(api_key=SecretStr(self.openai_api_key))
        if os.path.exists(self.index_path) and os.path.exists(self.store_path):
            print("Loading FAISS index from disk...")
            vectorstore = FAISS.load_local(
                self.index_dir, embeddings, allow_dangerous_deserialization=True
            )
            return vectorstore.as_retriever()
        else:
            raise FileNotFoundError(
                f"FAISS index not found in {self.index_dir}. Please run 'python backend/build_index.py' to build the index before starting the server."
            )

    def _load_categories(self):
        """Load category information directly from the saved summary."""
        if os.path.exists(self.category_summary_path):
            try:
                with open(self.category_summary_path, "r") as f:
                    category_summary = json.load(f)
                categories = list(category_summary.keys())
                print(f"Loaded categories: {categories}")
                return categories
            except Exception as e:
                print(f"Error loading category summary: {e}")
                return []
        else:
            print("Category summary not found, will extract from documents")
            return []

    def get_categories(self):
        """Get all available categories directly."""
        if self.categories:
            return self.categories

        # Fallback: extract from documents if summary not available
        try:
            sample_docs = self.retriever.get_relevant_documents("product", k=500)
            categories = set()
            for doc in sample_docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    if "category" in doc.metadata and doc.metadata["category"]:
                        category = str(doc.metadata["category"]).strip()
                        if category:
                            categories.add(category)
            return sorted(list(categories))
        except Exception as e:
            print(f"Error extracting categories: {e}")
            return []

    def _load_product_type_mappings(self):
        """Load dynamic product type mappings from JSON file."""
        mappings_file = os.path.join(self.index_dir, "product_type_mappings.json")
        if os.path.exists(mappings_file):
            try:
                with open(mappings_file, "r") as f:
                    mappings = json.load(f)
                print(f"Loaded {len(mappings)} dynamic product type mappings")
                return mappings
            except Exception as e:
                print(f"Error loading product type mappings: {e}")
                return {}
        else:
            print("Product type mappings not found, using empty mappings")
            return {}

    def get_product_type_mappings(self):
        """Get the loaded product type mappings."""
        return self.product_type_mappings

    def get_product_data(self, category: str, limit: int = 10):
        """
        Get sample product data for a specific category for slot relevance analysis.

        Args:
            category: The category to get products for
            limit: Maximum number of products to return

        Returns:
            List of product documents/metadata
        """
        try:
            # Search for products in the specified category
            query = f"category: {category}"
            docs = self.retriever.get_relevant_documents(query, k=limit)

            # Extract product information from documents
            products = []
            for doc in docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    product_info = {
                        "title": doc.metadata.get("title", ""),
                        "description": doc.page_content,
                        "category": doc.metadata.get("category", ""),
                        "sub_category": doc.metadata.get("sub_category", ""),
                        "brand": doc.metadata.get("brand_name", ""),
                        "material": doc.metadata.get("primary_material", ""),
                        "color": doc.metadata.get("colour", ""),
                        "size": doc.metadata.get("size", ""),
                        "style": doc.metadata.get("style", ""),
                        "room_type": doc.metadata.get("end_use", ""),
                        "price": doc.metadata.get("price", ""),
                        "full_text": f"{doc.page_content} {doc.metadata.get('title', '')} {doc.metadata.get('brand_name', '')} {doc.metadata.get('primary_material', '')}",
                    }
                    products.append(product_info)

            return products

        except Exception as e:
            print(f"Error getting product data for category {category}: {e}")
            return []

    def retrieve(self, query: str, k: int = 3):
        return self.retriever.get_relevant_documents(query, k=k)

    def search_knowledge(self, query: str, k: int = 5):
        """
        Search blog content with content type filtering.

        Args:
            query: Search query string
            k: Maximum number of results to return

        Returns:
            List of blog documents
        """
        try:
            # Get all relevant documents
            all_docs = self.retriever.get_relevant_documents(query, k=k * 2)

            # Filter for blog content only
            blog_docs = [
                doc for doc in all_docs if doc.metadata.get("content_type") == "blog"
            ]

            # Return top k blog results
            return blog_docs[:k]

        except Exception as e:
            print(f"Error searching knowledge: {e}")
            return []

    def search_products(self, query: str, category: str = None, k: int = 5):
        """
        Search product content with optional category filtering.

        Args:
            query: Search query string
            category: Optional category to filter by
            k: Maximum number of results to return

        Returns:
            List of product documents
        """
        try:
            # Build search query
            if category:
                search_query = f"{category} {query}"
            else:
                search_query = query

            # Get all relevant documents
            all_docs = self.retriever.get_relevant_documents(search_query, k=k * 2)

            # Filter for product content only
            product_docs = [
                doc for doc in all_docs if doc.metadata.get("content_type") == "product"
            ]

            # Return top k product results
            return product_docs[:k]

        except Exception as e:
            print(f"Error searching products: {e}")
            return []

    def search_hybrid(self, query: str, k: int = 5):
        """
        Search both content types and return balanced results.

        Args:
            query: Search query string
            k: Maximum number of results to return (total)

        Returns:
            List of documents with both blog and product content
        """
        try:
            # Calculate how many of each type to return
            blog_k = max(1, k // 2)
            product_k = k - blog_k

            # Search for blogs
            blog_docs = self.search_knowledge(query, k=blog_k)

            # Search for products
            product_docs = self.search_products(query, k=product_k)

            # Combine and return
            combined_docs = blog_docs + product_docs

            # Ensure we don't exceed k
            return combined_docs[:k]

        except Exception as e:
            print(f"Error in hybrid search: {e}")
            return []

    def search_by_domain(self, query: str, domain: str = None, k: int = 5):
        """
        Search content with optional domain filtering.
        This is a simplified version that focuses on content type rather than complex domain classification.

        Args:
            query: Search query string
            domain: Optional domain hint (e.g., "vastu", "design", "tips")
            k: Maximum number of results to return

        Returns:
            List of relevant documents
        """
        try:
            # If domain is specified, enhance the query
            if domain:
                enhanced_query = f"{domain} {query}"
            else:
                enhanced_query = query

            # Use hybrid search for domain-specific queries
            return self.search_hybrid(enhanced_query, k=k)

        except Exception as e:
            print(f"Error in domain search: {e}")
            return []

    def rank_by_quality(self, documents: list, query: str = None) -> list:
        """
        Rank documents by quality and relevance.

        Args:
            documents: List of documents to rank
            query: Optional query for relevance scoring

        Returns:
            List of documents ranked by quality
        """
        try:
            if not documents:
                return []

            # Simple quality scoring based on metadata and content
            scored_docs = []

            for doc in documents:
                score = 0.0

                # Base score from metadata quality
                metadata = doc.metadata if hasattr(doc, "metadata") else {}

                # Content type preference (blogs get slight preference for knowledge queries)
                if metadata.get("content_type") == "blog":
                    score += 0.1

                # Title quality
                if metadata.get("title"):
                    title = metadata["title"].strip()
                    if len(title) > 10:  # Longer titles often indicate better content
                        score += 0.1

                # Content length (reasonable length is better)
                content_length = (
                    len(doc.page_content) if hasattr(doc, "page_content") else 0
                )
                if 100 <= content_length <= 2000:  # Optimal content length
                    score += 0.2
                elif content_length > 2000:  # Very long content
                    score += 0.1

                # Category specificity
                if metadata.get("category") and metadata.get("sub_category"):
                    score += 0.1  # More specific categorization

                # Brand information (for products)
                if metadata.get("brand_name"):
                    score += 0.05

                # Price information (for products)
                if metadata.get("price"):
                    score += 0.05

                # Query relevance (if query provided)
                if query and hasattr(doc, "page_content"):
                    query_lower = query.lower()
                    content_lower = doc.page_content.lower()

                    # Exact phrase matches
                    if query_lower in content_lower:
                        score += 0.3

                    # Word matches
                    query_words = query_lower.split()
                    content_words = content_lower.split()
                    matches = sum(1 for word in query_words if word in content_words)
                    if matches > 0:
                        score += min(0.2, matches * 0.05)

                scored_docs.append((doc, score))

            # Sort by score (highest first)
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            # Return just the documents (without scores)
            return [doc for doc, score in scored_docs]

        except Exception as e:
            print(f"Error ranking documents by quality: {e}")
            return documents  # Return original order if ranking fails

    def get_content_statistics(self) -> dict:
        """
        Get statistics about the indexed content for performance monitoring.

        Returns:
            Dictionary with content statistics
        """
        try:
            # Sample documents to get statistics
            sample_docs = self.retriever.get_relevant_documents("", k=1000)

            if not sample_docs:
                return {"error": "No documents found"}

            # Count content types
            blog_count = 0
            product_count = 0
            other_count = 0

            # Analyze content lengths
            blog_lengths = []
            product_lengths = []

            for doc in sample_docs:
                content_type = (
                    doc.metadata.get("content_type", "unknown")
                    if hasattr(doc, "metadata")
                    else "unknown"
                )
                content_length = (
                    len(doc.page_content) if hasattr(doc, "page_content") else 0
                )

                if content_type == "blog":
                    blog_count += 1
                    blog_lengths.append(content_length)
                elif content_type == "product":
                    product_count += 1
                    product_lengths.append(content_length)
                else:
                    other_count += 1

            # Calculate averages
            avg_blog_length = (
                sum(blog_lengths) / len(blog_lengths) if blog_lengths else 0
            )
            avg_product_length = (
                sum(product_lengths) / len(product_lengths) if product_lengths else 0
            )

            return {
                "total_documents_sampled": len(sample_docs),
                "blog_count": blog_count,
                "product_count": product_count,
                "other_count": other_count,
                "avg_blog_length": round(avg_blog_length, 2),
                "avg_product_length": round(avg_product_length, 2),
                "categories_available": len(self.categories),
                "product_type_mappings": len(self.product_type_mappings),
            }

        except Exception as e:
            print(f"Error getting content statistics: {e}")
            return {"error": str(e)}
