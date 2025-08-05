#!/usr/bin/env python3
"""
Ollama Fine-Tuner - Main Application
A comprehensive system for fine-tuning local LLMs with Ollama integration
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from components.data_loader import DataLoaderUI
from components.prompt_unlocker import PromptUnlockerUI
from components.training_monitor import TrainingMonitorUI
from components.model_manager import ModelManagerUI
from components.deployment import DeploymentUI
from utils.config import Config
from utils.ollama_client import OllamaClient

def main():
    st.set_page_config(
        page_title="Ollama Fine-Tuner",
        page_icon="🦙",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize configuration
    config = Config()
    ollama_client = OllamaClient()
    
    # Sidebar navigation
    st.sidebar.title("🦙 Ollama Fine-Tuner")
    st.sidebar.markdown("---")
    
    page = st.sidebar.selectbox(
        "Navigate to:",
        [
            "📁 Data Loader",
            "🔓 Prompt Unlocker", 
            "📊 Training Monitor",
            "🤖 Model Manager",
            "🚀 Deployment"
        ]
    )
    
    # Main content area
    if page == "📁 Data Loader":
        data_loader = DataLoaderUI(config)
        data_loader.render()
        
    elif page == "🔓 Prompt Unlocker":
        prompt_unlocker = PromptUnlockerUI(config)
        prompt_unlocker.render()
        
    elif page == "📊 Training Monitor":
        training_monitor = TrainingMonitorUI(config)
        training_monitor.render()
        
    elif page == "🤖 Model Manager":
        model_manager = ModelManagerUI(config, ollama_client)
        model_manager.render()
        
    elif page == "🚀 Deployment":
        deployment = DeploymentUI(config, ollama_client)
        deployment.render()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Status:** " + ("🟢 Connected" if ollama_client.is_connected() else "🔴 Disconnected")
    )
    st.sidebar.markdown("Built with ❤️ for local LLM fine-tuning")

if __name__ == "__main__":
    main()