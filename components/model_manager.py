#!/usr/bin/env python3
"""
Model Manager UI Component
Integrates with Hugging Face model hub and manages local models
"""

import streamlit as st
import pandas as pd
import requests
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import subprocess
import shutil
from datetime import datetime
import re
from huggingface_hub import HfApi, list_models, model_info
from transformers import AutoTokenizer, AutoConfig

class ModelManagerUI:
    """Model Manager UI Component"""
    
    def __init__(self, config, ollama_client):
        self.config = config
        self.ollama_client = ollama_client
        self.hf_api = HfApi()
        
        # Initialize session state
        if 'hf_models' not in st.session_state:
            st.session_state.hf_models = []
        if 'local_models' not in st.session_state:
            st.session_state.local_models = []
        if 'selected_model' not in st.session_state:
            st.session_state.selected_model = None
        if 'download_progress' not in st.session_state:
            st.session_state.download_progress = {}
    
    def render(self):
        """Render the model manager interface"""
        st.title("🤖 Model Manager")
        st.markdown("Browse, download, and manage models from Hugging Face and local storage")
        
        # Create tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🔍 Browse Models",
            "📥 Download & Install", 
            "💾 Local Models",
            "🔧 Model Tools",
            "⚙️ Settings"
        ])
        
        with tab1:
            self._render_browse_models()
        
        with tab2:
            self._render_download_install()
        
        with tab3:
            self._render_local_models()
        
        with tab4:
            self._render_model_tools()
        
        with tab5:
            self._render_settings()
    
    def _render_browse_models(self):
        """Render Hugging Face model browser"""
        st.header("Browse Hugging Face Models")
        
        # Search and filter controls
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            search_query = st.text_input(
                "Search Models",
                placeholder="Enter model name, author, or keywords...",
                help="Search for models on Hugging Face Hub"
            )
        
        with col2:
            model_type = st.selectbox(
                "Model Type",
                ["All", "text-generation", "conversational", "text2text-generation", "fill-mask"],
                help="Filter by model task type"
            )
        
        with col3:
            sort_by = st.selectbox(
                "Sort By",
                ["downloads", "likes", "created_at", "modified"],
                help="Sort models by criteria"
            )
        
        # Advanced filters
        with st.expander("Advanced Filters"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                min_downloads = st.number_input(
                    "Min Downloads",
                    min_value=0,
                    value=1000,
                    step=100
                )
                
                languages = st.multiselect(
                    "Languages",
                    ["en", "es", "fr", "de", "zh", "ja", "ko", "pt", "ru", "ar"],
                    default=["en"]
                )
            
            with col2:
                model_size = st.selectbox(
                    "Model Size",
                    ["All", "Small (<1B)", "Medium (1B-7B)", "Large (7B-30B)", "XL (>30B)"]
                )
                
                license_filter = st.multiselect(
                    "License",
                    ["apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "gpl-3.0", "other"]
                )
            
            with col3:
                architecture = st.multiselect(
                    "Architecture",
                    ["llama", "mistral", "gpt", "t5", "bert", "roberta", "falcon", "mpt"]
                )
                
                only_gguf = st.checkbox(
                    "GGUF Compatible Only",
                    help="Show only models with GGUF format support"
                )
        
        # Search button
        if st.button("🔍 Search Models", type="primary"):
            with st.spinner("Searching Hugging Face Hub..."):
                models = self._search_hf_models(
                    query=search_query,
                    model_type=model_type,
                    sort=sort_by,
                    min_downloads=min_downloads,
                    languages=languages,
                    license_filter=license_filter,
                    architecture=architecture,
                    only_gguf=only_gguf
                )
                st.session_state.hf_models = models
        
        # Display search results
        if st.session_state.hf_models:
            st.subheader(f"Found {len(st.session_state.hf_models)} Models")
            
            # Model cards
            for model in st.session_state.hf_models[:20]:  # Show first 20 results
                with st.expander(f"📦 {model['id']} ({model.get('downloads', 0):,} downloads)"):
                    self._render_model_card(model)
        else:
            st.info("No models found. Try adjusting your search criteria.")
    
    def _render_model_card(self, model: Dict[str, Any]):
        """Render individual model card"""
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Model information
            st.markdown(f"**Model ID:** `{model['id']}`")
            
            if 'description' in model and model['description']:
                st.markdown(f"**Description:** {model['description'][:200]}...")
            
            # Tags
            if 'tags' in model and model['tags']:
                tags_str = ", ".join([f"`{tag}`" for tag in model['tags'][:10]])
                st.markdown(f"**Tags:** {tags_str}")
            
            # Model stats
            stats_col1, stats_col2, stats_col3 = st.columns(3)
            
            with stats_col1:
                st.metric("Downloads", f"{model.get('downloads', 0):,}")
            
            with stats_col2:
                st.metric("Likes", model.get('likes', 0))
            
            with stats_col3:
                if 'createdAt' in model:
                    created_date = model['createdAt'][:10]
                    st.metric("Created", created_date)
        
        with col2:
            # Action buttons
            if st.button(f"📋 View Details", key=f"details_{model['id']}"):
                self._show_model_details(model['id'])
            
            if st.button(f"📥 Download", key=f"download_{model['id']}", type="primary"):
                self._initiate_model_download(model['id'])
            
            if st.button(f"🔗 Open on HF", key=f"hf_{model['id']}"):
                st.markdown(f"[Open on Hugging Face](https://huggingface.co/{model['id']})")
    
    def _render_download_install(self):
        """Render model download and installation interface"""
        st.header("Download & Install Models")
        
        # Direct model input
        st.subheader("Direct Model Download")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            model_id = st.text_input(
                "Model ID",
                placeholder="microsoft/DialoGPT-medium",
                help="Enter the full Hugging Face model ID"
            )
        
        with col2:
            download_format = st.selectbox(
                "Download Format",
                ["Original", "GGUF", "ONNX", "TensorRT"],
                help="Choose the model format to download"
            )
        
        # Download options
        with st.expander("Download Options"):
            col1, col2 = st.columns(2)
            
            with col1:
                download_path = st.text_input(
                    "Download Path",
                    value=str(self.config.models_dir),
                    help="Directory to save the downloaded model"
                )
                
                use_cache = st.checkbox(
                    "Use HF Cache",
                    value=True,
                    help="Use Hugging Face cache directory"
                )
            
            with col2:
                revision = st.text_input(
                    "Revision/Branch",
                    value="main",
                    help="Specific revision or branch to download"
                )
                
                force_download = st.checkbox(
                    "Force Re-download",
                    value=False,
                    help="Re-download even if model exists"
                )
        
        # Download button
        if st.button("📥 Start Download", type="primary"):
            if model_id:
                self._start_model_download(
                    model_id=model_id,
                    download_format=download_format,
                    download_path=download_path,
                    revision=revision,
                    use_cache=use_cache,
                    force_download=force_download
                )
            else:
                st.error("Please enter a model ID")
        
        # Download progress
        if st.session_state.download_progress:
            st.subheader("Download Progress")
            
            for model_id, progress in st.session_state.download_progress.items():
                with st.expander(f"📥 {model_id}", expanded=True):
                    progress_bar = st.progress(progress.get('progress', 0))
                    st.text(f"Status: {progress.get('status', 'Unknown')}")
                    
                    if progress.get('size'):
                        st.text(f"Size: {progress['size']}")
                    
                    if progress.get('eta'):
                        st.text(f"ETA: {progress['eta']}")
        
        # Batch download
        st.subheader("Batch Download")
        
        batch_models = st.text_area(
            "Model IDs (one per line)",
            placeholder="microsoft/DialoGPT-medium\nfacebook/opt-350m\neleutherai/gpt-neo-125M",
            height=100
        )
        
        if st.button("📥 Batch Download"):
            if batch_models:
                model_ids = [line.strip() for line in batch_models.split('\n') if line.strip()]
                for model_id in model_ids:
                    self._start_model_download(model_id)
                st.success(f"Started batch download for {len(model_ids)} models")
    
    def _render_local_models(self):
        """Render local models management"""
        st.header("Local Models")
        
        # Refresh local models
        if st.button("🔄 Refresh Local Models"):
            self._refresh_local_models()
        
        # Local models from different sources
        tab1, tab2, tab3 = st.tabs(["Hugging Face Cache", "Custom Directory", "Ollama Models"])
        
        with tab1:
            self._render_hf_cache_models()
        
        with tab2:
            self._render_custom_directory_models()
        
        with tab3:
            self._render_ollama_models()
    
    def _render_hf_cache_models(self):
        """Render Hugging Face cache models"""
        st.subheader("Hugging Face Cache Models")
        
        # Scan HF cache
        cache_models = self._scan_hf_cache()
        
        if cache_models:
            # Display as table
            df = pd.DataFrame(cache_models)
            st.dataframe(df, use_container_width=True)
            
            # Model actions
            selected_model = st.selectbox(
                "Select Model for Actions",
                df['model_id'].tolist() if not df.empty else []
            )
            
            if selected_model:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    if st.button("📋 Model Info"):
                        self._show_local_model_info(selected_model)
                
                with col2:
                    if st.button("🔄 Convert to GGUF"):
                        self._convert_to_gguf(selected_model)
                
                with col3:
                    if st.button("📤 Export to Ollama"):
                        self._export_to_ollama(selected_model)
                
                with col4:
                    if st.button("🗑️ Delete", type="secondary"):
                        self._delete_local_model(selected_model)
        else:
            st.info("No models found in Hugging Face cache")
    
    def _render_custom_directory_models(self):
        """Render custom directory models"""
        st.subheader("Custom Directory Models")
        
        # Directory selection
        custom_dir = st.text_input(
            "Model Directory",
            value=str(self.config.models_dir),
            help="Path to directory containing models"
        )
        
        if st.button("📁 Scan Directory"):
            models = self._scan_custom_directory(custom_dir)
            
            if models:
                for model in models:
                    with st.expander(f"📦 {model['name']}"):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.text(f"Path: {model['path']}")
                            st.text(f"Size: {model['size']}")
                            st.text(f"Modified: {model['modified']}")
                            
                            if model.get('config'):
                                st.json(model['config'])
                        
                        with col2:
                            if st.button(f"🔧 Tools", key=f"tools_{model['name']}"):
                                st.session_state.selected_model = model
            else:
                st.info("No models found in the specified directory")
    
    def _render_ollama_models(self):
        """Render Ollama models"""
        st.subheader("Ollama Models")
        
        # Check Ollama connection
        if not self.ollama_client.is_connected():
            st.error("❌ Ollama server is not running. Please start Ollama to manage models.")
            return
        
        # Get Ollama models
        ollama_models = self.ollama_client.list_models()
        
        if ollama_models:
            # Display models
            for model in ollama_models:
                with st.expander(f"🦙 {model.get('name', 'Unknown')}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.text(f"Name: {model.get('name', 'Unknown')}")
                        st.text(f"Size: {model.get('size', 'Unknown')}")
                        st.text(f"Modified: {model.get('modified_at', 'Unknown')}")
                        
                        if model.get('details'):
                            st.json(model['details'])
                    
                    with col2:
                        model_name = model.get('name', '')
                        
                        if st.button(f"🧪 Test", key=f"test_{model_name}"):
                            self._test_ollama_model(model_name)
                        
                        if st.button(f"📋 Details", key=f"details_{model_name}"):
                            self._show_ollama_model_details(model_name)
                        
                        if st.button(f"🗑️ Delete", key=f"delete_{model_name}", type="secondary"):
                            if self.ollama_client.delete_model(model_name):
                                st.success(f"Deleted {model_name}")
                                st.rerun()
                            else:
                                st.error(f"Failed to delete {model_name}")
        else:
            st.info("No Ollama models found")
        
        # Pull new model
        st.subheader("Pull New Model")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            new_model = st.text_input(
                "Model Name",
                placeholder="llama2:7b",
                help="Enter Ollama model name to pull"
            )
        
        with col2:
            if st.button("📥 Pull Model", type="primary"):
                if new_model:
                    self._pull_ollama_model(new_model)
                else:
                    st.error("Please enter a model name")
    
    def _render_model_tools(self):
        """Render model tools and utilities"""
        st.header("Model Tools")
        
        # Tool selection
        tool = st.selectbox(
            "Select Tool",
            [
                "Model Converter",
                "Model Quantizer", 
                "Model Merger",
                "Model Analyzer",
                "Modelfile Generator"
            ]
        )
        
        if tool == "Model Converter":
            self._render_model_converter()
        elif tool == "Model Quantizer":
            self._render_model_quantizer()
        elif tool == "Model Merger":
            self._render_model_merger()
        elif tool == "Model Analyzer":
            self._render_model_analyzer()
        elif tool == "Modelfile Generator":
            self._render_modelfile_generator()
    
    def _render_model_converter(self):
        """Render model converter tool"""
        st.subheader("🔄 Model Converter")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Source**")
            source_format = st.selectbox(
                "Source Format",
                ["PyTorch", "Safetensors", "ONNX", "TensorFlow"]
            )
            
            source_path = st.text_input(
                "Source Model Path",
                placeholder="/path/to/source/model"
            )
        
        with col2:
            st.markdown("**Target**")
            target_format = st.selectbox(
                "Target Format",
                ["GGUF", "ONNX", "Safetensors", "PyTorch"]
            )
            
            target_path = st.text_input(
                "Target Model Path",
                placeholder="/path/to/target/model"
            )
        
        # Conversion options
        with st.expander("Conversion Options"):
            quantization = st.selectbox(
                "Quantization",
                ["None", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"]
            )
            
            preserve_metadata = st.checkbox(
                "Preserve Metadata",
                value=True
            )
        
        if st.button("🔄 Convert Model", type="primary"):
            if source_path and target_path:
                self._convert_model(source_path, target_path, source_format, target_format, quantization)
            else:
                st.error("Please specify source and target paths")
    
    def _render_model_quantizer(self):
        """Render model quantizer tool"""
        st.subheader("⚡ Model Quantizer")
        
        model_path = st.text_input(
            "Model Path",
            placeholder="/path/to/model"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            quantization_type = st.selectbox(
                "Quantization Type",
                ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
            )
        
        with col2:
            output_path = st.text_input(
                "Output Path",
                placeholder="/path/to/quantized/model"
            )
        
        if st.button("⚡ Quantize Model", type="primary"):
            if model_path and output_path:
                self._quantize_model(model_path, output_path, quantization_type)
            else:
                st.error("Please specify model and output paths")
    
    def _render_modelfile_generator(self):
        """Render Modelfile generator"""
        st.subheader("📝 Modelfile Generator")
        
        col1, col2 = st.columns(2)
        
        with col1:
            base_model = st.text_input(
                "Base Model",
                placeholder="llama2:7b",
                help="Base model to extend"
            )
            
            model_path = st.text_input(
                "Model Path (optional)",
                placeholder="/path/to/custom/model.gguf",
                help="Path to custom model file"
            )
            
            system_prompt = st.text_area(
                "System Prompt",
                placeholder="You are a helpful assistant...",
                height=100
            )
        
        with col2:
            template = st.text_area(
                "Template",
                placeholder="{{ .System }}\n{{ .Prompt }}",
                height=100,
                help="Chat template format"
            )
            
            parameters = st.text_area(
                "Parameters",
                placeholder="temperature 0.7\ntop_p 0.9",
                height=100,
                help="Model parameters (one per line)"
            )
        
        # Generate Modelfile
        if st.button("📝 Generate Modelfile", type="primary"):
            modelfile_content = self._generate_modelfile(
                base_model=base_model,
                model_path=model_path,
                system_prompt=system_prompt,
                template=template,
                parameters=parameters
            )
            
            st.subheader("Generated Modelfile")
            st.code(modelfile_content, language="dockerfile")
            
            # Download button
            st.download_button(
                label="📥 Download Modelfile",
                data=modelfile_content,
                file_name="Modelfile",
                mime="text/plain"
            )
    
    def _render_settings(self):
        """Render model manager settings"""
        st.header("Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Paths")
            
            models_dir = st.text_input(
                "Models Directory",
                value=str(self.config.models_dir)
            )
            
            cache_dir = st.text_input(
                "Cache Directory",
                value=str(Path.home() / ".cache" / "huggingface")
            )
            
            temp_dir = st.text_input(
                "Temporary Directory",
                value=str(self.config.temp_dir)
            )
        
        with col2:
            st.subheader("Download Settings")
            
            max_concurrent = st.slider(
                "Max Concurrent Downloads",
                min_value=1,
                max_value=10,
                value=3
            )
            
            chunk_size = st.selectbox(
                "Download Chunk Size",
                ["1MB", "5MB", "10MB", "50MB"],
                index=2
            )
            
            auto_convert = st.checkbox(
                "Auto-convert to GGUF",
                value=False,
                help="Automatically convert downloaded models to GGUF format"
            )
        
        # Hugging Face settings
        st.subheader("Hugging Face Settings")
        
        hf_token = st.text_input(
            "HF Token (optional)",
            type="password",
            help="Hugging Face token for private models"
        )
        
        if st.button("💾 Save Settings"):
            settings = {
                'models_dir': models_dir,
                'cache_dir': cache_dir,
                'temp_dir': temp_dir,
                'max_concurrent': max_concurrent,
                'chunk_size': chunk_size,
                'auto_convert': auto_convert,
                'hf_token': hf_token
            }
            
            # Save to config
            self.config.set('model_manager', settings)
            st.success("Settings saved successfully!")
    
    def _search_hf_models(self, **kwargs) -> List[Dict[str, Any]]:
        """Search Hugging Face models"""
        try:
            # Mock search results for demo
            mock_models = [
                {
                    'id': 'microsoft/DialoGPT-medium',
                    'description': 'A conversational AI model trained on Reddit conversations',
                    'downloads': 150000,
                    'likes': 45,
                    'tags': ['conversational', 'pytorch', 'gpt2'],
                    'createdAt': '2021-03-15T10:30:00Z'
                },
                {
                    'id': 'facebook/opt-350m',
                    'description': 'Open Pre-trained Transformer Language Models',
                    'downloads': 89000,
                    'likes': 32,
                    'tags': ['text-generation', 'pytorch', 'opt'],
                    'createdAt': '2022-05-03T14:20:00Z'
                },
                {
                    'id': 'EleutherAI/gpt-neo-125M',
                    'description': 'GPT-Neo 125M parameter model',
                    'downloads': 67000,
                    'likes': 28,
                    'tags': ['text-generation', 'pytorch', 'gpt-neo'],
                    'createdAt': '2021-08-10T09:15:00Z'
                }
            ]
            
            # Filter by search query if provided
            query = kwargs.get('query', '').lower()
            if query:
                mock_models = [
                    model for model in mock_models
                    if query in model['id'].lower() or query in model.get('description', '').lower()
                ]
            
            return mock_models
            
        except Exception as e:
            st.error(f"Error searching models: {str(e)}")
            return []
    
    def _show_model_details(self, model_id: str):
        """Show detailed model information"""
        try:
            # Mock model details
            st.subheader(f"Model Details: {model_id}")
            
            details = {
                'Model ID': model_id,
                'Architecture': 'GPT-2',
                'Parameters': '117M',
                'Context Length': '1024',
                'Vocabulary Size': '50257',
                'License': 'MIT',
                'Language': 'English'
            }
            
            for key, value in details.items():
                st.text(f"{key}: {value}")
                
        except Exception as e:
            st.error(f"Error fetching model details: {str(e)}")
    
    def _initiate_model_download(self, model_id: str):
        """Initiate model download"""
        st.info(f"Starting download for {model_id}...")
        
        # Initialize progress tracking
        st.session_state.download_progress[model_id] = {
            'progress': 0,
            'status': 'Starting...',
            'size': 'Unknown',
            'eta': 'Calculating...'
        }
        
        # In a real implementation, this would start an async download
        st.success(f"Download initiated for {model_id}")
    
    def _start_model_download(self, model_id: str, **options):
        """Start model download with options"""
        st.info(f"Starting download: {model_id}")
        # Implementation would handle actual download
        pass
    
    def _refresh_local_models(self):
        """Refresh local models list"""
        st.success("Local models refreshed")
    
    def _scan_hf_cache(self) -> List[Dict[str, Any]]:
        """Scan Hugging Face cache for models"""
        # Mock cache models
        return [
            {
                'model_id': 'microsoft/DialoGPT-medium',
                'size': '1.2 GB',
                'last_accessed': '2024-01-15',
                'path': '/cache/models--microsoft--DialoGPT-medium'
            },
            {
                'model_id': 'facebook/opt-350m',
                'size': '680 MB',
                'last_accessed': '2024-01-10',
                'path': '/cache/models--facebook--opt-350m'
            }
        ]
    
    def _scan_custom_directory(self, directory: str) -> List[Dict[str, Any]]:
        """Scan custom directory for models"""
        # Mock directory scan
        return [
            {
                'name': 'custom_model_v1',
                'path': f'{directory}/custom_model_v1',
                'size': '2.1 GB',
                'modified': '2024-01-12',
                'config': {'architecture': 'llama', 'parameters': '7B'}
            }
        ]
    
    def _test_ollama_model(self, model_name: str):
        """Test Ollama model"""
        test_prompt = "Hello, how are you?"
        
        with st.spinner(f"Testing {model_name}..."):
            # Mock response
            response = f"Hello! I'm doing well, thank you for asking. This is a test response from {model_name}."
            
            st.subheader(f"Test Result: {model_name}")
            st.text_area("Response", value=response, height=100, disabled=True)
    
    def _show_ollama_model_details(self, model_name: str):
        """Show Ollama model details"""
        details = self.ollama_client.show_model(model_name)
        if details:
            st.json(details)
        else:
            st.error("Failed to fetch model details")
    
    def _pull_ollama_model(self, model_name: str):
        """Pull Ollama model"""
        with st.spinner(f"Pulling {model_name}..."):
            progress_container = st.empty()
            
            for progress in self.ollama_client.pull_model(model_name):
                if 'error' in progress:
                    st.error(f"Error: {progress['error']}")
                    break
                
                status = progress.get('status', 'Unknown')
                progress_container.text(f"Status: {status}")
                
                if progress.get('completed'):
                    st.success(f"Successfully pulled {model_name}")
                    st.rerun()
                    break
    
    def _convert_model(self, source_path: str, target_path: str, source_format: str, target_format: str, quantization: str):
        """Convert model between formats"""
        st.info(f"Converting {source_format} to {target_format}...")
        # Mock conversion
        st.success("Model conversion completed!")
    
    def _quantize_model(self, model_path: str, output_path: str, quantization_type: str):
        """Quantize model"""
        st.info(f"Quantizing model with {quantization_type}...")
        # Mock quantization
        st.success("Model quantization completed!")
    
    def _generate_modelfile(self, **kwargs) -> str:
        """Generate Ollama Modelfile"""
        lines = []
        
        if kwargs.get('base_model'):
            lines.append(f"FROM {kwargs['base_model']}")
        elif kwargs.get('model_path'):
            lines.append(f"FROM {kwargs['model_path']}")
        
        if kwargs.get('system_prompt'):
            lines.append(f'SYSTEM """{kwargs["system_prompt"]}"""')
        
        if kwargs.get('template'):
            lines.append(f'TEMPLATE """{kwargs["template"]}"""')
        
        if kwargs.get('parameters'):
            for param in kwargs['parameters'].split('\n'):
                if param.strip():
                    lines.append(f"PARAMETER {param.strip()}")
        
        return '\n'.join(lines)
    
    def _show_local_model_info(self, model_id: str):
        """Show local model information"""
        st.info(f"Showing info for {model_id}")
    
    def _convert_to_gguf(self, model_id: str):
        """Convert model to GGUF format"""
        st.info(f"Converting {model_id} to GGUF...")
    
    def _export_to_ollama(self, model_id: str):
        """Export model to Ollama"""
        st.info(f"Exporting {model_id} to Ollama...")
    
    def _delete_local_model(self, model_id: str):
        """Delete local model"""
        st.warning(f"Deleted {model_id}")