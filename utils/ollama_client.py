#!/usr/bin/env python3
"""
Ollama Client for API Integration
"""

import requests
import json
import subprocess
import time
from typing import Dict, List, Optional, Any, Generator
from pathlib import Path
import logging

class OllamaClient:
    """Client for interacting with Ollama server and CLI"""
    
    def __init__(self, host: str = "http://localhost:11434", timeout: int = 30):
        self.host = host.rstrip('/')
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        
    def is_connected(self) -> bool:
        """Check if Ollama server is running"""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all available models"""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=self.timeout)
            response.raise_for_status()
            return response.json().get('models', [])
        except Exception as e:
            self.logger.error(f"Error listing models: {e}")
            return []
    
    def pull_model(self, model_name: str) -> Generator[Dict[str, Any], None, None]:
        """Pull a model from registry with streaming progress"""
        try:
            response = requests.post(
                f"{self.host}/api/pull",
                json={"name": model_name},
                stream=True,
                timeout=None
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        yield json.loads(line.decode('utf-8'))
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            self.logger.error(f"Error pulling model {model_name}: {e}")
            yield {"error": str(e)}
    
    def create_model(self, model_name: str, modelfile_path: str) -> Generator[Dict[str, Any], None, None]:
        """Create a model from Modelfile"""
        try:
            with open(modelfile_path, 'r', encoding='utf-8') as f:
                modelfile_content = f.read()
            
            response = requests.post(
                f"{self.host}/api/create",
                json={
                    "name": model_name,
                    "modelfile": modelfile_content
                },
                stream=True,
                timeout=None
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        yield json.loads(line.decode('utf-8'))
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            self.logger.error(f"Error creating model {model_name}: {e}")
            yield {"error": str(e)}
    
    def delete_model(self, model_name: str) -> bool:
        """Delete a model"""
        try:
            response = requests.delete(
                f"{self.host}/api/delete",
                json={"name": model_name},
                timeout=self.timeout
            )
            response.raise_for_status()
            return True
        except Exception as e:
            self.logger.error(f"Error deleting model {model_name}: {e}")
            return False
    
    def generate(self, model: str, prompt: str, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Generate text with streaming response"""
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                **kwargs
            }
            
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                stream=True,
                timeout=None
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        yield json.loads(line.decode('utf-8'))
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            self.logger.error(f"Error generating with model {model}: {e}")
            yield {"error": str(e)}
    
    def chat(self, model: str, messages: List[Dict[str, str]], **kwargs) -> Generator[Dict[str, Any], None, None]:
        """Chat with model using messages format"""
        try:
            payload = {
                "model": model,
                "messages": messages,
                **kwargs
            }
            
            response = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                stream=True,
                timeout=None
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        yield json.loads(line.decode('utf-8'))
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            self.logger.error(f"Error chatting with model {model}: {e}")
            yield {"error": str(e)}
    
    def show_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a model"""
        try:
            response = requests.post(
                f"{self.host}/api/show",
                json={"name": model_name},
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.logger.error(f"Error showing model {model_name}: {e}")
            return None
    
    def copy_model(self, source: str, destination: str) -> bool:
        """Copy a model"""
        try:
            response = requests.post(
                f"{self.host}/api/copy",
                json={
                    "source": source,
                    "destination": destination
                },
                timeout=self.timeout
            )
            response.raise_for_status()
            return True
        except Exception as e:
            self.logger.error(f"Error copying model {source} to {destination}: {e}")
            return False
    
    def run_cli_command(self, command: List[str]) -> subprocess.CompletedProcess:
        """Run Ollama CLI command"""
        try:
            full_command = ["ollama"] + command
            result = subprocess.run(
                full_command,
                capture_output=True,
                text=True,
                timeout=self.timeout
            )
            return result
        except Exception as e:
            self.logger.error(f"Error running CLI command {command}: {e}")
            return subprocess.CompletedProcess(
                args=command,
                returncode=1,
                stdout="",
                stderr=str(e)
            )
    
    def get_server_info(self) -> Optional[Dict[str, Any]]:
        """Get server information"""
        try:
            response = requests.get(f"{self.host}/api/version", timeout=self.timeout)
            if response.status_code == 200:
                return response.json()
            return None
        except:
            return None
    
    def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check"""
        status = {
            "server_running": False,
            "version": None,
            "models_count": 0,
            "cli_available": False
        }
        
        # Check server
        if self.is_connected():
            status["server_running"] = True
            
            # Get version
            version_info = self.get_server_info()
            if version_info:
                status["version"] = version_info.get("version")
            
            # Count models
            models = self.list_models()
            status["models_count"] = len(models)
        
        # Check CLI
        try:
            result = subprocess.run(["ollama", "--version"], 
                                  capture_output=True, text=True, timeout=5)
            status["cli_available"] = result.returncode == 0
        except:
            pass
        
        return status