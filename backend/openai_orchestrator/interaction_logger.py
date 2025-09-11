"""
Interaction Logger for Qwen Orchestrator
Captures every interaction for fine-tuning dataset creation and performance analysis
"""

import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from .response_validator import ValidationResult


@dataclass
class InteractionLog:
    """Complete interaction log entry"""

    timestamp: str
    session_id: str
    user_query: str
    conversation_history: str

    # Analysis results
    intent: str
    confidence: float
    entities: Dict[str, Any]
    needs_clarification: bool
    clarify_question: str
    decision: Dict[str, Any]

    # Processing details
    processing_time: float
    evidence_used: List[str]
    products_suggested: List[str]
    response_generated: str

    # Validation results
    validation_errors: List[str]
    confidence_score: float
    needs_fallback: bool

    # Performance metrics
    token_count: int
    model_used: str
    retrieval_time: float
    total_response_time: float


class InteractionLogger:
    """Logs all interactions for fine-tuning and analysis"""

    def __init__(self, log_dir: str = None, max_logs: int = 10000):
        # Use absolute path to backend/logs if no specific directory provided
        if log_dir is None:
            # Get the backend directory (2 levels up from this file)
            current_file = Path(__file__)
            backend_dir = current_file.parent.parent
            log_dir = str(backend_dir / "logs")

        self.log_dir = Path(log_dir)
        self.max_logs = max_logs
        self.log_dir.mkdir(exist_ok=True)

        # Setup logging
        self.setup_logging()

        # Session tracking
        self.session_counter = 0
        self.current_session = None

    def setup_logging(self):
        """Setup logging configuration"""
        log_file = self.log_dir / "qwen_interactions.log"

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

        self.logger = logging.getLogger("QwenInteractionLogger")

    def start_session(self) -> str:
        """Start a new conversation session"""
        self.session_counter += 1
        self.current_session = f"session_{self.session_counter}_{int(time.time())}"
        return self.current_session

    def log_interaction(
        self,
        user_query: str,
        conversation_history: str,
        analysis_result: ValidationResult,
        evidence_used: List[str],
        products_suggested: List[str],
        response_generated: str,
        processing_time: float,
        retrieval_time: float,
        token_count: int,
        model_used: str = "qwen2.5-1.5b-int8",
    ) -> None:
        """Log a complete interaction"""

        if not self.current_session:
            self.start_session()

        # Create interaction log
        interaction = InteractionLog(
            timestamp=datetime.now().isoformat(),
            session_id=self.current_session,
            user_query=user_query,
            conversation_history=conversation_history,
            # Analysis results
            intent=analysis_result.cleaned_data.get("intent", "unknown"),
            confidence=analysis_result.cleaned_data.get("confidence", 0.0),
            entities=analysis_result.cleaned_data.get("entities", {}),
            needs_clarification=analysis_result.cleaned_data.get(
                "needs_clarification", False
            ),
            clarify_question=analysis_result.cleaned_data.get("clarify_question", ""),
            decision=analysis_result.cleaned_data.get("decision", {}),
            # Processing details
            processing_time=processing_time,
            evidence_used=evidence_used,
            products_suggested=products_suggested,
            response_generated=response_generated,
            # Validation results
            validation_errors=analysis_result.validation_errors,
            confidence_score=analysis_result.confidence_score,
            needs_fallback=analysis_result.needs_fallback,
            # Performance metrics
            token_count=token_count,
            model_used=model_used,
            retrieval_time=retrieval_time,
            total_response_time=processing_time + retrieval_time,
        )

        # Log to file
        self._write_log_entry(interaction)

        # Log to console
        self.logger.info(
            f"Interaction logged: {interaction.intent} (confidence: {interaction.confidence_score:.2f})"
        )

    def _write_log_entry(self, interaction: InteractionLog) -> None:
        """Write log entry to file"""
        log_file = (
            self.log_dir / f"interactions_{datetime.now().strftime('%Y%m%d')}.jsonl"
        )

        # Convert to dict and write as JSONL
        entry = asdict(interaction)

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # Rotate logs if needed
        self._rotate_logs()

    def _rotate_logs(self) -> None:
        """Rotate old log files"""
        log_files = list(self.log_dir.glob("interactions_*.jsonl"))

        if len(log_files) > 10:  # Keep last 10 days
            log_files.sort()
            for old_file in log_files[:-10]:
                old_file.unlink()

    def get_fine_tuning_dataset(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_confidence: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """Extract fine-tuning dataset from logs"""
        dataset = []

        # Find relevant log files
        if start_date and end_date:
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            date_range = [start_dt, end_dt]
        else:
            # Default to last 7 days
            end_dt = datetime.now()
            start_dt = end_dt.replace(day=end_dt.day - 7)
            date_range = [start_dt, end_dt]

        # Read log files
        for log_file in self.log_dir.glob("interactions_*.jsonl"):
            try:
                file_date = datetime.strptime(log_file.stem.split("_")[1], "%Y%m%d")
                if start_dt <= file_date <= end_dt:
                    with open(log_file, "r", encoding="utf-8") as f:
                        for line in f:
                            entry = json.loads(line.strip())

                            # Filter by confidence
                            if entry.get("confidence_score", 0) >= min_confidence:
                                # Format for fine-tuning
                                training_example = self._format_for_training(entry)
                                if training_example:
                                    dataset.append(training_example)
            except Exception as e:
                self.logger.warning(f"Error reading log file {log_file}: {e}")

        return dataset

    def _format_for_training(self, entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Format log entry for fine-tuning dataset"""
        try:
            # Intent classification example
            intent_example = {
                "instruction": "Classify the intent and extract entities for this home decor query.",
                "input": entry["user_query"],
                "output": {
                    "intent": entry["intent"],
                    "confidence": entry["confidence"],
                    "entities": entry["entities"],
                    "needs_clarification": entry["needs_clarification"],
                    "clarify_question": entry["clarify_question"],
                    "decision": entry["decision"],
                },
            }

            # Response generation example
            response_example = {
                "instruction": "Generate a helpful home decor response based on the analysis and evidence.",
                "input": {
                    "query": entry["user_query"],
                    "intent": entry["intent"],
                    "entities": entry["entities"],
                    "evidence": entry["evidence_used"],
                },
                "output": entry["response_generated"],
            }

            return {
                "intent_classification": intent_example,
                "response_generation": response_example,
                "metadata": {
                    "timestamp": entry["timestamp"],
                    "confidence": entry["confidence_score"],
                    "processing_time": entry["processing_time"],
                },
            }

        except Exception as e:
            self.logger.warning(f"Error formatting training example: {e}")
            return None

    def get_performance_metrics(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get performance metrics from logs"""
        metrics = {
            "total_interactions": 0,
            "avg_response_time": 0.0,
            "avg_retrieval_time": 0.0,
            "intent_distribution": {},
            "confidence_distribution": {},
            "validation_error_rate": 0.0,
            "fallback_rate": 0.0,
        }

        total_time = 0.0
        total_retrieval_time = 0.0
        total_errors = 0
        total_fallbacks = 0

        # Read logs and calculate metrics
        for log_file in self.log_dir.glob("interactions_*.jsonl"):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    for line in f:
                        entry = json.loads(line.strip())

                        # Count interactions
                        metrics["total_interactions"] += 1

                        # Accumulate times
                        total_time += entry.get("total_response_time", 0)
                        total_retrieval_time += entry.get("retrieval_time", 0)

                        # Count intents
                        intent = entry.get("intent", "unknown")
                        metrics["intent_distribution"][intent] = (
                            metrics["intent_distribution"].get(intent, 0) + 1
                        )

                        # Count confidence levels
                        confidence = entry.get("confidence_score", 0)
                        conf_bucket = f"{int(confidence * 10) * 10}-{(int(confidence * 10) + 1) * 10}%"
                        metrics["confidence_distribution"][conf_bucket] = (
                            metrics["confidence_distribution"].get(conf_bucket, 0) + 1
                        )

                        # Count errors and fallbacks
                        if entry.get("validation_errors"):
                            total_errors += 1
                        if entry.get("needs_fallback", False):
                            total_fallbacks += 1

            except Exception as e:
                self.logger.warning(f"Error reading log file {log_file}: {e}")

        # Calculate averages
        if metrics["total_interactions"] > 0:
            metrics["avg_response_time"] = round(
                total_time / metrics["total_interactions"], 3
            )
            metrics["avg_retrieval_time"] = round(
                total_retrieval_time / metrics["total_interactions"], 3
            )
            metrics["validation_error_rate"] = round(
                total_errors / metrics["total_interactions"], 3
            )
            metrics["fallback_rate"] = round(
                total_fallbacks / metrics["total_interactions"], 3
            )

        return metrics

    def export_training_data(
        self, output_file: str = "fine_tuning_dataset.json", min_confidence: float = 0.7
    ) -> str:
        """Export training dataset to file"""
        dataset = self.get_fine_tuning_dataset(min_confidence=min_confidence)

        output_path = self.log_dir / output_file

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        self.logger.info(
            f"Training dataset exported: {len(dataset)} examples to {output_path}"
        )
        return str(output_path)

    def clear_logs(self) -> None:
        """Clear all log files"""
        for log_file in self.log_dir.glob("interactions_*.jsonl"):
            log_file.unlink()

        self.logger.info("All interaction logs cleared")

    def close(self) -> None:
        """Close logger and release file handles"""
        # Remove all handlers to release file handles
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)


# Convenience functions
def log_interaction(
    user_query: str, analysis_result: ValidationResult, **kwargs
) -> None:
    """Quick logging function"""
    logger = InteractionLogger()
    logger.log_interaction(user_query, analysis_result, **kwargs)


def get_training_dataset(min_confidence: float = 0.7) -> List[Dict[str, Any]]:
    """Quick function to get training dataset"""
    logger = InteractionLogger()
    return logger.get_fine_tuning_dataset(min_confidence=min_confidence)
