#!/usr/bin/env python3
"""
Configuration Management for Ollama Fine-Tuner
"""

import os
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional

class Config:
    """Configuration manager for the fine-tuning system"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.project_root = Path(__file__).parent.parent
        self.config_path = config_path or self.project_root / "config.yaml"
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or create default"""
        default_config = {
            "paths": {
                "data_dir": str(self.project_root / "data"),
                "models_dir": str(self.project_root / "models"),
                "output_dir": str(self.project_root / "output"),
                "temp_dir": str(self.project_root / "temp"),
                "logs_dir": str(self.project_root / "logs")
            },
            "ollama": {
                "host": "http://localhost:11434",
                "timeout": 30,
                "max_retries": 3
            },
            "training": {
                "batch_size": 4,
                "learning_rate": 2e-4,
                "num_epochs": 3,
                "max_seq_length": 2048,
                "warmup_steps": 100,
                "save_steps": 500,
                "eval_steps": 250,
                "logging_steps": 50
            },
            "data_processing": {
                "chunk_size": 512,
                "chunk_overlap": 50,
                "max_file_size_mb": 100,
                "supported_formats": ["pdf", "txt", "jsonl", "json", "docx"]
            },
            "ui": {
                "theme": "dark",
                "max_display_tokens": 1000,
                "refresh_interval": 5
            }
        }
        
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    # Merge with defaults
                    return self._merge_configs(default_config, loaded_config)
            except Exception as e:
                print(f"Error loading config: {e}. Using defaults.")
                return default_config
        else:
            # Create default config file
            self._save_config(default_config)
            return default_config
    
    def _merge_configs(self, default: Dict, loaded: Dict) -> Dict:
        """Recursively merge loaded config with defaults"""
        result = default.copy()
        for key, value in loaded.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        return result
    
    def _save_config(self, config: Dict[str, Any]):
        """Save configuration to file"""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set configuration value using dot notation"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        self._save_config(self.config)
    
    def ensure_directories(self):
        """Ensure all configured directories exist"""
        for path_key, path_value in self.config.get("paths", {}).items():
            Path(path_value).mkdir(parents=True, exist_ok=True)
    
    @property
    def data_dir(self) -> Path:
        return Path(self.get("paths.data_dir"))
    
    @property
    def models_dir(self) -> Path:
        return Path(self.get("paths.models_dir"))
    
    @property
    def output_dir(self) -> Path:
        return Path(self.get("paths.output_dir"))
    
    @property
    def temp_dir(self) -> Path:
        return Path(self.get("paths.temp_dir"))
    
    @property
    def logs_dir(self) -> Path:
        return Path(self.get("paths.logs_dir"))
    
    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary"""
        return self.config.copy()
    
    def save(self):
        """Save current configuration to file"""
        self._save_config(self.config)