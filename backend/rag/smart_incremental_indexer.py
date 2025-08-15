#!/usr/bin/env python3
"""
Smart Incremental Indexer for FAISS

This system enables:
1. Resume failed builds from where they left off
2. Incremental updates (only process new content)
3. Massive cost savings on future updates
"""

import os
import json
import hashlib
import pickle
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging

from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

logger = logging.getLogger(__name__)


class SmartIncrementalIndexer:
    """
    Smart incremental indexing system that saves costs by:
    - Resuming failed builds
    - Only processing new/modified content
    - Maintaining existing embeddings
    """

    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # File paths for tracking state
        self.progress_file = self.index_dir / "build_progress.json"
        self.file_hashes_file = self.index_dir / "file_hashes.json"
        self.index_state_file = self.index_dir / "index_state.json"

        # Load existing state
        self.existing_metadata = self.load_existing_metadata()
        self.existing_file_hashes = self.load_file_hashes()
        self.build_progress = self.load_build_progress()

    def load_existing_metadata(self) -> Dict:
        """Load existing index metadata if available"""
        metadata_file = self.index_dir / "unified_metadata.json"
        if metadata_file.exists():
            try:
                with open(metadata_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load existing metadata: {e}")
        return {}

    def load_file_hashes(self) -> Dict[str, str]:
        """Load file hashes for change detection"""
        if self.file_hashes_file.exists():
            try:
                with open(self.file_hashes_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load file hashes: {e}")
        return {}

    def load_build_progress(self) -> Dict:
        """Load build progress to resume failed builds"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load build progress: {e}")
        return {
            "status": "not_started",
            "completed_batches": [],
            "failed_batches": [],
            "total_documents": 0,
            "processed_documents": 0,
            "last_updated": None,
        }

    def calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of file content"""
        try:
            with open(file_path, "rb") as f:
                content = f.read()
                return hashlib.sha256(content).hexdigest()
        except Exception as e:
            logger.error(f"Error calculating hash for {file_path}: {e}")
            return ""

    def detect_new_or_modified_content(
        self, content_files: List[str]
    ) -> Tuple[List[str], List[str]]:
        """
        Detect new or modified content files

        Returns:
            Tuple of (new_files, modified_files)
        """
        new_files = []
        modified_files = []

        for file_path in content_files:
            file_hash = self.calculate_file_hash(file_path)
            existing_hash = self.existing_file_hashes.get(file_path)

            if existing_hash is None:
                # New file
                new_files.append(file_path)
                logger.debug(f"New file detected: {os.path.basename(file_path)}")
            elif existing_hash != file_hash:
                # Modified file
                modified_files.append(file_path)
                logger.info(f"🔄 Modified file detected: {os.path.basename(file_path)}")

            # Update hash
            self.existing_file_hashes[file_path] = file_hash

        return new_files, modified_files

    def save_file_hashes(self):
        """Save current file hashes for future change detection"""
        try:
            with open(self.file_hashes_file, "w") as f:
                json.dump(self.existing_file_hashes, f, indent=2)
            logger.info("💾 File hashes saved for future change detection")
        except Exception as e:
            logger.error(f"Error saving file hashes: {e}")

    def update_build_progress(self, batch_info: Dict):
        """Update build progress tracking"""
        self.build_progress.update(batch_info)
        self.build_progress["last_updated"] = datetime.now().isoformat()

        try:
            with open(self.progress_file, "w") as f:
                json.dump(self.build_progress, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving build progress: {e}")

    def can_resume_build(self) -> bool:
        """Check if we can resume a failed build"""
        # Check if we have existing index files
        has_existing_index = (self.index_dir / "index.faiss").exists() and (
            self.index_dir / "index.pkl"
        ).exists()

        # Check if we have progress tracking
        has_progress = (
            self.build_progress["status"] == "in_progress"
            and len(self.build_progress["completed_batches"]) > 0
        )

        return has_existing_index or has_progress

    def get_resume_point(self) -> Dict:
        """Get information about where to resume the build"""
        if not self.can_resume_build():
            return {"can_resume": False}

        # Check existing index files
        existing_index = self.load_existing_index()
        if existing_index:
            # Try to get document count from existing index
            try:
                doc_count = len(existing_index.docstore._dict)
                return {
                    "can_resume": True,
                    "existing_index": True,
                    "documents_processed": doc_count,
                    "resume_message": f"🔄 Resuming with existing index containing {doc_count} documents",
                }
            except:
                pass

        # Check progress tracking
        completed = self.build_progress["completed_batches"]
        failed = self.build_progress["failed_batches"]

        if completed:
            return {
                "can_resume": True,
                "existing_index": False,
                "completed_batches": completed,
                "failed_batches": failed,
                "total_processed": self.build_progress["processed_documents"],
                "resume_message": f"🔄 Resuming build from batch {len(completed) + 1}",
            }

        return {"can_resume": False}

    def load_existing_index(self) -> Optional[FAISS]:
        """Load existing FAISS index if available"""
        try:
            if (self.index_dir / "index.faiss").exists() and (
                self.index_dir / "index.pkl"
            ).exists():
                logger.info("📚 Loading existing FAISS index...")
                return FAISS.load_local(str(self.index_dir))
        except Exception as e:
            logger.warning(f"Could not load existing index: {e}")
        return None

    def save_index_state(self, index: FAISS, metadata: Dict):
        """Save index state for future incremental updates"""
        try:
            # Save FAISS index
            index.save_local(str(self.index_dir))

            # Save metadata
            metadata_file = self.index_dir / "unified_metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2)

            # Save index state
            index_state = {
                "total_documents": metadata.get("total_documents", 0),
                "content_types": metadata.get("content_types", {}),
                "last_build": datetime.now().isoformat(),
                "index_version": "1.0",
            }

            with open(self.index_state_file, "w") as f:
                json.dump(index_state, f, indent=2)

            logger.info("💾 Index state saved successfully")

        except Exception as e:
            logger.error(f"Error saving index state: {e}")

    def get_incremental_update_plan(
        self, new_files: List[str], modified_files: List[str]
    ) -> Dict:
        """Generate plan for incremental update"""
        total_new = len(new_files) + len(modified_files)

        if total_new == 0:
            return {
                "update_needed": False,
                "message": "✅ No updates needed - all content is current",
            }

        # Estimate API calls for incremental update
        estimated_api_calls = max(1, total_new // 100)  # Rough estimate

        return {
            "update_needed": True,
            "new_files": len(new_files),
            "modified_files": len(modified_files),
            "total_new_content": total_new,
            "estimated_api_calls": estimated_api_calls,
            "estimated_cost_savings": f"~${(estimated_api_calls * 0.01):.2f} vs full rebuild",
            "message": f"🔄 Incremental update: {total_new} documents, ~{estimated_api_calls} API calls",
        }

    def cleanup_failed_build(self):
        """Clean up failed build artifacts"""
        try:
            # Remove progress file to start fresh
            if self.progress_file.exists():
                os.remove(self.progress_file)

            # Reset build progress
            self.build_progress = {
                "status": "not_started",
                "completed_batches": [],
                "failed_batches": [],
                "total_documents": 0,
                "processed_documents": 0,
                "last_updated": None,
            }

            logger.info("🧹 Failed build artifacts cleaned up")

        except Exception as e:
            logger.error(f"Error cleaning up failed build: {e}")


def test_incremental_indexer():
    """Test the incremental indexer functionality"""
    print("🧪 Testing Smart Incremental Indexer...")
    print("=" * 50)

    # Create test instance
    test_dir = "test_index"
    indexer = SmartIncrementalIndexer(test_dir)

    # Test resume capability
    resume_info = indexer.get_resume_point()
    if resume_info["can_resume"]:
        print(f"🔄 Resume available: {resume_info['resume_message']}")
    else:
        print("✅ No resume needed - starting fresh")

    # Test file change detection
    test_files = ["test1.txt", "test2.txt"]
    new_files, modified_files = indexer.detect_new_or_modified_content(test_files)

    print(f"📝 New files: {len(new_files)}")
    print(f"🔄 Modified files: {len(modified_files)}")

    # Test incremental update plan
    update_plan = indexer.get_incremental_update_plan(new_files, modified_files)
    print(f"📋 Update plan: {update_plan['message']}")

    # Cleanup
    import shutil

    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)

    print("✅ Test completed successfully")


if __name__ == "__main__":
    test_incremental_indexer()
