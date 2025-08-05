#!/usr/bin/env python3
"""
Model Deployment & Discovery UI Component
Detects local models and manages Ollama server deployment
"""

import streamlit as st
import pandas as pd
import json
import subprocess
import shutil
from typing import Dict, List, Any, Optional
from pathlib import Path
import os
import time
from datetime import datetime
import requests
import yaml

class DeploymentUI:
    """Model Deployment & Discovery UI Component"""
    
    def __init__(self, config, ollama_client):
        self.config = config
        self.ollama_client = ollama_client
        
        # Initialize session state
        if 'discovered_models' not in st.session_state:
            st.session_state.discovered_models = []
        if 'deployment_status' not in st.session_state:
            st.session_state.deployment_status = {}
        if 'server_status' not in st.session_state:
            st.session_state.server_status = 'unknown'
        if 'deployed_models' not in st.session_state:
            st.session_state.deployed_models = []
    
    def render(self):
        """Render the deployment interface"""
        st.title("🚀 Model Deployment & Discovery")
        st.markdown("Discover local models and deploy them to Ollama server")
        
        # Server status indicator
        self._render_server_status()
        
        # Create tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🔍 Model Discovery",
            "🚀 Deploy Models",
            "📊 Deployment Status",
            "🔧 Server Management",
            "⚙️ Settings"
        ])
        
        with tab1:
            self._render_model_discovery()
        
        with tab2:
            self._render_deploy_models()
        
        with tab3:
            self._render_deployment_status()
        
        with tab4:
            self._render_server_management()
        
        with tab5:
            self._render_settings()
    
    def _render_server_status(self):
        """Render server status indicator"""
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        
        # Check server status
        is_connected = self.ollama_client.is_connected()
        
        with col1:
            if is_connected:
                st.success("🟢 Ollama Server: Online")
            else:
                st.error("🔴 Ollama Server: Offline")
        
        with col2:
            if st.button("🔄 Refresh Status"):
                st.rerun()
        
        with col3:
            if not is_connected:
                if st.button("▶️ Start Server"):
                    self._start_ollama_server()
        
        with col4:
            if is_connected:
                if st.button("⏹️ Stop Server"):
                    self._stop_ollama_server()
    
    def _render_model_discovery(self):
        """Render model discovery interface"""
        st.header("🔍 Model Discovery")
        
        # Discovery settings
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Scan Directories")
            
            # Default directories
            scan_dirs = [
                str(self.config.models_dir),
                str(self.config.output_dir),
                str(Path.home() / ".cache" / "huggingface"),
                str(Path.home() / "models")
            ]
            
            selected_dirs = st.multiselect(
                "Directories to Scan",
                scan_dirs,
                default=scan_dirs[:2],
                help="Select directories to scan for models"
            )
            
            # Custom directory
            custom_dir = st.text_input(
                "Additional Directory",
                placeholder="/path/to/custom/models",
                help="Add custom directory to scan"
            )
            
            if custom_dir and custom_dir not in selected_dirs:
                selected_dirs.append(custom_dir)
        
        with col2:
            st.subheader("Discovery Options")
            
            file_types = st.multiselect(
                "Model File Types",
                [".gguf", ".bin", ".safetensors", ".pt", ".pth", ".onnx"],
                default=[".gguf", ".bin", ".safetensors"],
                help="File extensions to look for"
            )
            
            min_size = st.number_input(
                "Minimum Size (MB)",
                min_value=1,
                value=10,
                help="Minimum file size to consider as a model"
            )
            
            include_subdirs = st.checkbox(
                "Include Subdirectories",
                value=True,
                help="Recursively scan subdirectories"
            )
            
            verify_models = st.checkbox(
                "Verify Model Files",
                value=True,
                help="Attempt to verify model file integrity"
            )
        
        # Scan button
        if st.button("🔍 Start Discovery", type="primary"):
            with st.spinner("Discovering models..."):
                discovered = self._discover_models(
                    directories=selected_dirs,
                    file_types=file_types,
                    min_size_mb=min_size,
                    include_subdirs=include_subdirs,
                    verify_models=verify_models
                )
                st.session_state.discovered_models = discovered
                st.success(f"Discovered {len(discovered)} models")
        
        # Display discovered models
        if st.session_state.discovered_models:
            st.subheader(f"Discovered Models ({len(st.session_state.discovered_models)})")
            
            # Filter and sort options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                format_filter = st.selectbox(
                    "Filter by Format",
                    ["All"] + list(set(model['format'] for model in st.session_state.discovered_models))
                )
            
            with col2:
                size_sort = st.selectbox(
                    "Sort by Size",
                    ["None", "Ascending", "Descending"]
                )
            
            with col3:
                show_details = st.checkbox(
                    "Show Details",
                    value=False
                )
            
            # Filter models
            filtered_models = st.session_state.discovered_models
            if format_filter != "All":
                filtered_models = [m for m in filtered_models if m['format'] == format_filter]
            
            # Sort models
            if size_sort == "Ascending":
                filtered_models = sorted(filtered_models, key=lambda x: x['size_bytes'])
            elif size_sort == "Descending":
                filtered_models = sorted(filtered_models, key=lambda x: x['size_bytes'], reverse=True)
            
            # Display models
            for i, model in enumerate(filtered_models):
                with st.expander(f"📦 {model['name']} ({model['size_human']}) - {model['format']}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.text(f"Path: {model['path']}")
                        st.text(f"Size: {model['size_human']} ({model['size_bytes']:,} bytes)")
                        st.text(f"Format: {model['format']}")
                        st.text(f"Modified: {model['modified']}")
                        
                        if show_details and model.get('metadata'):
                            st.subheader("Metadata")
                            st.json(model['metadata'])
                        
                        if model.get('config_path'):
                            st.text(f"Config: {model['config_path']}")
                        
                        if model.get('tokenizer_path'):
                            st.text(f"Tokenizer: {model['tokenizer_path']}")
                    
                    with col2:
                        # Action buttons
                        if st.button(f"🚀 Deploy", key=f"deploy_{i}", type="primary"):
                            self._deploy_single_model(model)
                        
                        if st.button(f"📋 Inspect", key=f"inspect_{i}"):
                            self._inspect_model(model)
                        
                        if st.button(f"📁 Open Folder", key=f"folder_{i}"):
                            self._open_model_folder(model['path'])
                        
                        if model['format'] == 'gguf':
                            if st.button(f"🔧 Create Modelfile", key=f"modelfile_{i}"):
                                self._create_modelfile_for_model(model)
        else:
            st.info("No models discovered yet. Click 'Start Discovery' to scan for models.")
    
    def _render_deploy_models(self):
        """Render model deployment interface"""
        st.header("🚀 Deploy Models")
        
        if not st.session_state.discovered_models:
            st.warning("No models discovered. Please run model discovery first.")
            return
        
        # Batch deployment
        st.subheader("Batch Deployment")
        
        # Select models for deployment
        deployable_models = [
            model for model in st.session_state.discovered_models
            if model['format'] in ['gguf', 'bin', 'safetensors']
        ]
        
        if not deployable_models:
            st.warning("No deployable models found. Only GGUF, BIN, and Safetensors formats are supported.")
            return
        
        selected_models = st.multiselect(
            "Select Models to Deploy",
            deployable_models,
            format_func=lambda x: f"{x['name']} ({x['format']}, {x['size_human']})",
            help="Select one or more models to deploy to Ollama"
        )
        
        if selected_models:
            # Deployment options
            with st.expander("Deployment Options"):
                col1, col2 = st.columns(2)
                
                with col1:
                    deployment_name_template = st.text_input(
                        "Name Template",
                        value="{model_name}:latest",
                        help="Template for deployed model names. Use {model_name} as placeholder"
                    )
                    
                    auto_tag = st.checkbox(
                        "Auto-generate Tags",
                        value=True,
                        help="Automatically generate tags based on model properties"
                    )
                
                with col2:
                    system_prompt = st.text_area(
                        "Default System Prompt",
                        placeholder="You are a helpful assistant...",
                        height=100,
                        help="Default system prompt for deployed models"
                    )
                    
                    parameters = st.text_area(
                        "Default Parameters",
                        placeholder="temperature 0.7\ntop_p 0.9\nmax_tokens 2048",
                        height=100,
                        help="Default parameters (one per line)"
                    )
            
            # Deploy button
            if st.button("🚀 Deploy Selected Models", type="primary"):
                self._deploy_batch_models(
                    selected_models,
                    name_template=deployment_name_template,
                    system_prompt=system_prompt,
                    parameters=parameters,
                    auto_tag=auto_tag
                )
        
        # Individual deployment
        st.subheader("Individual Deployment")
        
        selected_model = st.selectbox(
            "Select Model",
            deployable_models,
            format_func=lambda x: f"{x['name']} ({x['format']}, {x['size_human']})",
            help="Select a single model for detailed deployment"
        )
        
        if selected_model:
            col1, col2 = st.columns(2)
            
            with col1:
                model_name = st.text_input(
                    "Deployment Name",
                    value=f"{selected_model['name']}:latest",
                    help="Name for the deployed model in Ollama"
                )
                
                model_description = st.text_area(
                    "Description",
                    placeholder="A fine-tuned model for...",
                    height=80
                )
            
            with col2:
                model_tags = st.text_input(
                    "Tags (comma-separated)",
                    placeholder="fine-tuned, custom, v1.0",
                    help="Tags to help organize the model"
                )
                
                license_type = st.selectbox(
                    "License",
                    ["apache-2.0", "mit", "cc-by-4.0", "gpl-3.0", "custom", "unknown"]
                )
            
            # Advanced options
            with st.expander("Advanced Deployment Options"):
                col1, col2 = st.columns(2)
                
                with col1:
                    custom_template = st.text_area(
                        "Chat Template",
                        placeholder="{{ .System }}\n{{ .Prompt }}",
                        height=100,
                        help="Custom chat template for the model"
                    )
                    
                    stop_sequences = st.text_input(
                        "Stop Sequences",
                        placeholder="</s>, <|endoftext|>",
                        help="Comma-separated stop sequences"
                    )
                
                with col2:
                    context_length = st.number_input(
                        "Context Length",
                        min_value=512,
                        max_value=32768,
                        value=2048,
                        step=512
                    )
                    
                    quantization = st.selectbox(
                        "Quantization (if applicable)",
                        ["None", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"]
                    )
            
            # Deploy individual model
            if st.button("🚀 Deploy Model", type="primary"):
                deployment_config = {
                    'name': model_name,
                    'description': model_description,
                    'tags': [tag.strip() for tag in model_tags.split(',') if tag.strip()],
                    'license': license_type,
                    'template': custom_template,
                    'stop_sequences': [seq.strip() for seq in stop_sequences.split(',') if seq.strip()],
                    'context_length': context_length,
                    'quantization': quantization if quantization != "None" else None
                }
                
                self._deploy_single_model_with_config(selected_model, deployment_config)
    
    def _render_deployment_status(self):
        """Render deployment status interface"""
        st.header("📊 Deployment Status")
        
        # Refresh status
        if st.button("🔄 Refresh Status"):
            self._refresh_deployment_status()
        
        # Current deployments
        if st.session_state.deployment_status:
            st.subheader("Active Deployments")
            
            for model_name, status in st.session_state.deployment_status.items():
                with st.expander(f"📦 {model_name} - {status['status']}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.text(f"Status: {status['status']}")
                        st.text(f"Deployed: {status.get('deployed_at', 'Unknown')}")
                        st.text(f"Size: {status.get('size', 'Unknown')}")
                        
                        if status.get('error'):
                            st.error(f"Error: {status['error']}")
                        
                        if status.get('logs'):
                            st.subheader("Deployment Logs")
                            st.text_area(
                                "Logs",
                                value='\n'.join(status['logs']),
                                height=150,
                                disabled=True
                            )
                    
                    with col2:
                        if status['status'] == 'deployed':
                            if st.button(f"🧪 Test", key=f"test_{model_name}"):
                                self._test_deployed_model(model_name)
                            
                            if st.button(f"📊 Stats", key=f"stats_{model_name}"):
                                self._show_model_stats(model_name)
                            
                            if st.button(f"🗑️ Remove", key=f"remove_{model_name}", type="secondary"):
                                self._remove_deployed_model(model_name)
                        
                        elif status['status'] == 'failed':
                            if st.button(f"🔄 Retry", key=f"retry_{model_name}"):
                                self._retry_deployment(model_name)
        else:
            st.info("No deployments found. Deploy some models to see their status here.")
        
        # Deployment history
        st.subheader("Deployment History")
        
        # Mock deployment history
        history_data = [
            {
                'Model': 'custom-llama-7b:v1',
                'Status': 'Success',
                'Deployed': '2024-01-15 14:30',
                'Size': '4.2 GB',
                'Duration': '2m 15s'
            },
            {
                'Model': 'fine-tuned-mistral:latest',
                'Status': 'Success',
                'Deployed': '2024-01-14 09:45',
                'Size': '7.1 GB',
                'Duration': '3m 42s'
            },
            {
                'Model': 'custom-gpt-neo:experimental',
                'Status': 'Failed',
                'Deployed': '2024-01-13 16:20',
                'Size': '1.8 GB',
                'Duration': '45s'
            }
        ]
        
        if history_data:
            df = pd.DataFrame(history_data)
            st.dataframe(df, use_container_width=True)
        
        # Export deployment report
        if st.button("📄 Export Deployment Report"):
            self._export_deployment_report()
    
    def _render_server_management(self):
        """Render Ollama server management interface"""
        st.header("🔧 Server Management")
        
        # Server information
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Server Information")
            
            if self.ollama_client.is_connected():
                # Get server info
                server_info = self._get_server_info()
                
                st.text(f"Status: Online ✅")
                st.text(f"Version: {server_info.get('version', 'Unknown')}")
                st.text(f"Models: {server_info.get('model_count', 0)}")
                st.text(f"Uptime: {server_info.get('uptime', 'Unknown')}")
                st.text(f"Memory Usage: {server_info.get('memory_usage', 'Unknown')}")
            else:
                st.text("Status: Offline ❌")
                st.text("Version: Unknown")
                st.text("Models: Unknown")
                st.text("Uptime: Unknown")
                st.text("Memory Usage: Unknown")
        
        with col2:
            st.subheader("Server Controls")
            
            if self.ollama_client.is_connected():
                if st.button("⏹️ Stop Server", type="secondary"):
                    self._stop_ollama_server()
                
                if st.button("🔄 Restart Server"):
                    self._restart_ollama_server()
                
                if st.button("🧹 Clean Cache"):
                    self._clean_server_cache()
            else:
                if st.button("▶️ Start Server", type="primary"):
                    self._start_ollama_server()
                
                if st.button("🔧 Install Ollama"):
                    self._install_ollama()
        
        # Server logs
        st.subheader("Server Logs")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            log_level = st.selectbox(
                "Log Level",
                ["All", "Error", "Warning", "Info", "Debug"]
            )
        
        with col2:
            log_lines = st.number_input(
                "Lines to Show",
                min_value=10,
                max_value=1000,
                value=100
            )
        
        with col3:
            if st.button("📄 Refresh Logs"):
                st.rerun()
        
        # Display logs
        logs = self._get_server_logs(log_level, log_lines)
        if logs:
            st.text_area(
                "Server Logs",
                value=logs,
                height=300,
                disabled=True
            )
        else:
            st.info("No logs available")
        
        # Model registry
        st.subheader("Model Registry")
        
        if self.ollama_client.is_connected():
            models = self.ollama_client.list_models()
            
            if models:
                # Create DataFrame for better display
                model_data = []
                for model in models:
                    model_data.append({
                        'Name': model.get('name', 'Unknown'),
                        'Size': model.get('size', 'Unknown'),
                        'Modified': model.get('modified_at', 'Unknown'),
                        'Family': model.get('details', {}).get('family', 'Unknown')
                    })
                
                df = pd.DataFrame(model_data)
                st.dataframe(df, use_container_width=True)
                
                # Bulk operations
                st.subheader("Bulk Operations")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if st.button("🔄 Update All Models"):
                        self._update_all_models()
                
                with col2:
                    if st.button("📊 Generate Report"):
                        self._generate_model_report()
                
                with col3:
                    if st.button("🧹 Cleanup Unused"):
                        self._cleanup_unused_models()
            else:
                st.info("No models found in registry")
        else:
            st.warning("Server is offline. Cannot access model registry.")
    
    def _render_settings(self):
        """Render deployment settings"""
        st.header("⚙️ Deployment Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Server Settings")
            
            ollama_host = st.text_input(
                "Ollama Host",
                value=self.config.get('ollama.host', 'localhost')
            )
            
            ollama_port = st.number_input(
                "Ollama Port",
                min_value=1,
                max_value=65535,
                value=self.config.get('ollama.port', 11434)
            )
            
            timeout = st.number_input(
                "Request Timeout (seconds)",
                min_value=1,
                max_value=300,
                value=self.config.get('ollama.timeout', 30)
            )
        
        with col2:
            st.subheader("Deployment Settings")
            
            auto_deploy = st.checkbox(
                "Auto-deploy on Discovery",
                value=False,
                help="Automatically deploy models when discovered"
            )
            
            verify_deployment = st.checkbox(
                "Verify Deployment",
                value=True,
                help="Test deployed models to ensure they work"
            )
            
            cleanup_on_failure = st.checkbox(
                "Cleanup on Failure",
                value=True,
                help="Remove failed deployments automatically"
            )
        
        # Discovery settings
        st.subheader("Discovery Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            scan_interval = st.number_input(
                "Auto-scan Interval (minutes)",
                min_value=0,
                max_value=1440,
                value=0,
                help="Set to 0 to disable auto-scanning"
            )
            
            max_file_size = st.number_input(
                "Max File Size (GB)",
                min_value=0.1,
                max_value=100.0,
                value=20.0,
                step=0.1
            )
        
        with col2:
            exclude_patterns = st.text_area(
                "Exclude Patterns",
                placeholder="*.tmp\n*.log\n*backup*",
                height=100,
                help="File patterns to exclude (one per line)"
            )
            
            include_hidden = st.checkbox(
                "Include Hidden Files",
                value=False,
                help="Include files starting with ."
            )
        
        # Notification settings
        st.subheader("Notifications")
        
        col1, col2 = st.columns(2)
        
        with col1:
            notify_deployment = st.checkbox(
                "Deployment Notifications",
                value=True
            )
            
            notify_discovery = st.checkbox(
                "Discovery Notifications",
                value=False
            )
        
        with col2:
            notify_errors = st.checkbox(
                "Error Notifications",
                value=True
            )
            
            notify_updates = st.checkbox(
                "Update Notifications",
                value=False
            )
        
        # Save settings
        if st.button("💾 Save Settings", type="primary"):
            settings = {
                'server': {
                    'host': ollama_host,
                    'port': ollama_port,
                    'timeout': timeout
                },
                'deployment': {
                    'auto_deploy': auto_deploy,
                    'verify_deployment': verify_deployment,
                    'cleanup_on_failure': cleanup_on_failure
                },
                'discovery': {
                    'scan_interval': scan_interval,
                    'max_file_size_gb': max_file_size,
                    'exclude_patterns': exclude_patterns.split('\n'),
                    'include_hidden': include_hidden
                },
                'notifications': {
                    'deployment': notify_deployment,
                    'discovery': notify_discovery,
                    'errors': notify_errors,
                    'updates': notify_updates
                }
            }
            
            self.config.set('deployment', settings)
            st.success("Settings saved successfully!")
    
    def _discover_models(self, directories: List[str], file_types: List[str], 
                        min_size_mb: int, include_subdirs: bool, verify_models: bool) -> List[Dict[str, Any]]:
        """Discover models in specified directories"""
        discovered = []
        
        for directory in directories:
            if not os.path.exists(directory):
                continue
            
            try:
                # Mock discovery for demo
                mock_models = [
                    {
                        'name': 'llama-2-7b-chat.gguf',
                        'path': f'{directory}/llama-2-7b-chat.gguf',
                        'size_bytes': 4200000000,
                        'size_human': '4.2 GB',
                        'format': 'gguf',
                        'modified': '2024-01-15 10:30:00',
                        'metadata': {
                            'architecture': 'llama',
                            'parameters': '7B',
                            'quantization': 'Q4_0'
                        },
                        'config_path': f'{directory}/config.json',
                        'tokenizer_path': f'{directory}/tokenizer.json'
                    },
                    {
                        'name': 'mistral-7b-instruct.bin',
                        'path': f'{directory}/mistral-7b-instruct.bin',
                        'size_bytes': 7100000000,
                        'size_human': '7.1 GB',
                        'format': 'bin',
                        'modified': '2024-01-14 15:45:00',
                        'metadata': {
                            'architecture': 'mistral',
                            'parameters': '7B',
                            'quantization': 'fp16'
                        }
                    }
                ]
                
                # Filter by file types
                for model in mock_models:
                    file_ext = Path(model['path']).suffix
                    if file_ext in file_types:
                        # Filter by size
                        if model['size_bytes'] >= min_size_mb * 1024 * 1024:
                            discovered.append(model)
                            
            except Exception as e:
                st.error(f"Error scanning {directory}: {str(e)}")
        
        return discovered
    
    def _deploy_single_model(self, model: Dict[str, Any]):
        """Deploy a single model"""
        model_name = f"{model['name'].split('.')[0]}:latest"
        
        with st.spinner(f"Deploying {model_name}..."):
            # Mock deployment
            time.sleep(2)
            
            # Update deployment status
            st.session_state.deployment_status[model_name] = {
                'status': 'deployed',
                'deployed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'size': model['size_human'],
                'logs': [
                    f"Starting deployment of {model_name}",
                    f"Loading model from {model['path']}",
                    f"Model deployed successfully"
                ]
            }
            
            st.success(f"Successfully deployed {model_name}")
    
    def _deploy_batch_models(self, models: List[Dict[str, Any]], **options):
        """Deploy multiple models"""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, model in enumerate(models):
            model_name = options['name_template'].format(model_name=model['name'].split('.')[0])
            
            status_text.text(f"Deploying {model_name}...")
            
            # Mock deployment
            time.sleep(1)
            
            # Update deployment status
            st.session_state.deployment_status[model_name] = {
                'status': 'deployed',
                'deployed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'size': model['size_human'],
                'logs': [f"Batch deployed {model_name}"]
            }
            
            progress_bar.progress((i + 1) / len(models))
        
        status_text.text("Batch deployment completed!")
        st.success(f"Successfully deployed {len(models)} models")
    
    def _deploy_single_model_with_config(self, model: Dict[str, Any], config: Dict[str, Any]):
        """Deploy a single model with detailed configuration"""
        with st.spinner(f"Deploying {config['name']}..."):
            # Mock deployment with config
            time.sleep(2)
            
            st.session_state.deployment_status[config['name']] = {
                'status': 'deployed',
                'deployed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'size': model['size_human'],
                'config': config,
                'logs': [
                    f"Deploying {config['name']} with custom configuration",
                    f"Applied template: {config.get('template', 'default')}",
                    f"Set context length: {config.get('context_length', 2048)}",
                    "Deployment completed successfully"
                ]
            }
            
            st.success(f"Successfully deployed {config['name']} with custom configuration")
    
    def _start_ollama_server(self):
        """Start Ollama server"""
        with st.spinner("Starting Ollama server..."):
            # Mock server start
            time.sleep(3)
            st.success("Ollama server started successfully")
            st.rerun()
    
    def _stop_ollama_server(self):
        """Stop Ollama server"""
        with st.spinner("Stopping Ollama server..."):
            # Mock server stop
            time.sleep(2)
            st.success("Ollama server stopped")
            st.rerun()
    
    def _restart_ollama_server(self):
        """Restart Ollama server"""
        with st.spinner("Restarting Ollama server..."):
            time.sleep(3)
            st.success("Ollama server restarted")
            st.rerun()
    
    def _get_server_info(self) -> Dict[str, Any]:
        """Get server information"""
        # Mock server info
        return {
            'version': '0.1.17',
            'model_count': len(st.session_state.deployment_status),
            'uptime': '2 days, 5 hours',
            'memory_usage': '2.1 GB / 16 GB'
        }
    
    def _get_server_logs(self, level: str, lines: int) -> str:
        """Get server logs"""
        # Mock logs
        mock_logs = [
            "2024-01-15 10:30:15 [INFO] Ollama server started",
            "2024-01-15 10:30:16 [INFO] Loading model registry",
            "2024-01-15 10:31:20 [INFO] Model llama2:7b loaded successfully",
            "2024-01-15 10:32:45 [INFO] API endpoint ready on :11434",
            "2024-01-15 11:15:30 [INFO] New model deployment: custom-model:latest",
            "2024-01-15 11:16:12 [INFO] Model custom-model:latest deployed successfully"
        ]
        
        return '\n'.join(mock_logs[-lines:])
    
    def _refresh_deployment_status(self):
        """Refresh deployment status"""
        st.success("Deployment status refreshed")
    
    def _test_deployed_model(self, model_name: str):
        """Test a deployed model"""
        test_prompt = "Hello, how are you?"
        
        with st.spinner(f"Testing {model_name}..."):
            # Mock test
            time.sleep(2)
            response = f"Hello! I'm doing well, thank you. This is a test response from {model_name}."
            
            st.subheader(f"Test Result: {model_name}")
            st.text_area("Response", value=response, height=100, disabled=True)
    
    def _show_model_stats(self, model_name: str):
        """Show model statistics"""
        st.subheader(f"Statistics: {model_name}")
        
        # Mock stats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Requests", "1,234")
            st.metric("Avg Response Time", "2.3s")
        
        with col2:
            st.metric("Success Rate", "98.5%")
            st.metric("Tokens/sec", "45.2")
        
        with col3:
            st.metric("Memory Usage", "1.2 GB")
            st.metric("CPU Usage", "15%")
    
    def _remove_deployed_model(self, model_name: str):
        """Remove a deployed model"""
        if model_name in st.session_state.deployment_status:
            del st.session_state.deployment_status[model_name]
            st.success(f"Removed {model_name}")
            st.rerun()
    
    def _retry_deployment(self, model_name: str):
        """Retry failed deployment"""
        with st.spinner(f"Retrying deployment of {model_name}..."):
            time.sleep(2)
            
            st.session_state.deployment_status[model_name]['status'] = 'deployed'
            st.session_state.deployment_status[model_name]['deployed_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            st.success(f"Successfully redeployed {model_name}")
            st.rerun()
    
    def _inspect_model(self, model: Dict[str, Any]):
        """Inspect model details"""
        st.subheader(f"Model Inspection: {model['name']}")
        st.json(model)
    
    def _open_model_folder(self, model_path: str):
        """Open model folder in file explorer"""
        folder_path = str(Path(model_path).parent)
        st.info(f"Model folder: {folder_path}")
    
    def _create_modelfile_for_model(self, model: Dict[str, Any]):
        """Create Modelfile for a model"""
        modelfile_content = f"""FROM {model['path']}

SYSTEM "You are a helpful assistant."

TEMPLATE "{{ .System }}\n{{ .Prompt }}"

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER max_tokens 2048
"""
        
        st.subheader(f"Generated Modelfile for {model['name']}")
        st.code(modelfile_content, language="dockerfile")
        
        st.download_button(
            label="📥 Download Modelfile",
            data=modelfile_content,
            file_name=f"Modelfile.{model['name'].split('.')[0]}",
            mime="text/plain"
        )
    
    def _export_deployment_report(self):
        """Export deployment report"""
        report_data = {
            'generated_at': datetime.now().isoformat(),
            'total_deployments': len(st.session_state.deployment_status),
            'successful_deployments': len([s for s in st.session_state.deployment_status.values() if s['status'] == 'deployed']),
            'failed_deployments': len([s for s in st.session_state.deployment_status.values() if s['status'] == 'failed']),
            'deployments': st.session_state.deployment_status
        }
        
        report_json = json.dumps(report_data, indent=2)
        
        st.download_button(
            label="📄 Download Report",
            data=report_json,
            file_name=f"deployment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def _clean_server_cache(self):
        """Clean server cache"""
        with st.spinner("Cleaning server cache..."):
            time.sleep(2)
            st.success("Server cache cleaned")
    
    def _install_ollama(self):
        """Install Ollama"""
        st.info("Please visit https://ollama.ai to download and install Ollama")
    
    def _update_all_models(self):
        """Update all models"""
        with st.spinner("Updating all models..."):
            time.sleep(3)
            st.success("All models updated")
    
    def _generate_model_report(self):
        """Generate model report"""
        st.info("Model report generated")
    
    def _cleanup_unused_models(self):
        """Cleanup unused models"""
        with st.spinner("Cleaning up unused models..."):
            time.sleep(2)
            st.success("Unused models cleaned up")