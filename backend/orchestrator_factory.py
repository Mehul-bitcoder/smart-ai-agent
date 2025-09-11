"""
Orchestrator Factory
Factory pattern for creating and switching between different orchestrators
"""

from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class OrchestratorFactory:
    """Factory for creating orchestrators based on configuration"""
    
    @staticmethod
    def create_orchestrator(orchestrator_type: str, config: Optional[Dict[str, Any]] = None) -> Any:
        """
        Create orchestrator based on type
        
        Args:
            orchestrator_type: Type of orchestrator ("openai" only for now)
            config: Configuration dictionary for the orchestrator
            
        Returns:
            Orchestrator instance
            
        Raises:
            ValueError: If orchestrator type is unknown
        """
        
        if orchestrator_type == "openai":
            from openai_orchestrator.openai_service import OpenAIOrchestrator
            logger.info("Creating OpenAI Orchestrator")
            return OpenAIOrchestrator(config or {})
            
        else:
            raise ValueError(f"Unknown orchestrator type: {orchestrator_type}. Only 'openai' is supported currently.")
    
    @staticmethod
    def get_available_orchestrators() -> list:
        """Get list of available orchestrator types"""
        return ["openai"]  # Only OpenAI for now
    
    @staticmethod
    def validate_orchestrator_config(orchestrator_type: str, config: Dict[str, Any]) -> bool:
        """
        Validate configuration for a specific orchestrator type
        
        Args:
            orchestrator_type: Type of orchestrator
            config: Configuration to validate
            
        Returns:
            True if valid, False otherwise
        """
        
        if orchestrator_type == "openai":
            # OpenAI requires API key
            return "OPENAI_API_KEY" in config or "api_key" in config
            
        return False
    
    @staticmethod
    def get_default_config(orchestrator_type: str) -> Dict[str, Any]:
        """
        Get default configuration for a specific orchestrator type
        
        Args:
            orchestrator_type: Type of orchestrator
            
        Returns:
            Default configuration dictionary
        """
        
        if orchestrator_type == "openai":
            return {
                "model": "gpt-4o-mini",
                "max_tokens": 300,
                "temperature": 0.1,
                "timeout": 30
            }
            
        return {}
    
    @staticmethod
    def health_check_all_orchestrators(configs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Perform health check on all configured orchestrators
        
        Args:
            configs: Dictionary of orchestrator_type -> config mappings
            
        Returns:
            Dictionary of orchestrator_type -> health_status mappings
        """
        
        health_results = {}
        
        for orchestrator_type, config in configs.items():
            try:
                orchestrator = OrchestratorFactory.create_orchestrator(orchestrator_type, config)
                health_status = orchestrator.health_check()
                health_results[orchestrator_type] = health_status
                
            except Exception as e:
                health_results[orchestrator_type] = {
                    "status": "unhealthy",
                    "error": str(e),
                    "orchestrator_type": orchestrator_type
                }
        
        return health_results
