#!/usr/bin/env python3
"""
Data Loader UI Component
Handles file uploads, preprocessing, and dataset management
"""

import streamlit as st
import pandas as pd
import json
import jsonlines
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import PyPDF2
import docx
from io import BytesIO
import re
from transformers import AutoTokenizer
import tempfile
import os

class DataLoaderUI:
    """Data Loader UI Component"""
    
    def __init__(self, config):
        self.config = config
        self.supported_formats = config.get("data_processing.supported_formats", ["pdf", "txt", "jsonl", "json", "docx"])
        self.chunk_size = config.get("data_processing.chunk_size", 512)
        self.chunk_overlap = config.get("data_processing.chunk_overlap", 50)
        self.max_file_size = config.get("data_processing.max_file_size_mb", 100) * 1024 * 1024
        
        # Initialize session state
        if 'datasets' not in st.session_state:
            st.session_state.datasets = []
        if 'current_dataset' not in st.session_state:
            st.session_state.current_dataset = None
    
    def render(self):
        """Render the data loader interface"""
        st.title("📁 Data Loader")
        st.markdown("Upload and preprocess datasets for fine-tuning")
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload", "🔧 Preprocess", "📊 Summary", "💾 Manage"])
        
        with tab1:
            self._render_upload_tab()
        
        with tab2:
            self._render_preprocess_tab()
        
        with tab3:
            self._render_summary_tab()
        
        with tab4:
            self._render_manage_tab()
    
    def _render_upload_tab(self):
        """Render file upload interface"""
        st.header("Upload Files")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            type=self.supported_formats,
            accept_multiple_files=True,
            help=f"Supported formats: {', '.join(self.supported_formats.upper())}"
        )
        
        if uploaded_files:
            st.success(f"Uploaded {len(uploaded_files)} file(s)")
            
            # Display file information
            file_info = []
            for file in uploaded_files:
                size_mb = len(file.getvalue()) / (1024 * 1024)
                file_info.append({
                    "Name": file.name,
                    "Type": file.type,
                    "Size (MB)": f"{size_mb:.2f}",
                    "Status": "✅ Ready" if size_mb <= self.max_file_size / (1024 * 1024) else "❌ Too large"
                })
            
            df = pd.DataFrame(file_info)
            st.dataframe(df, use_container_width=True)
            
            # Dataset name input
            dataset_name = st.text_input(
                "Dataset Name",
                value=f"dataset_{len(st.session_state.datasets) + 1}",
                help="Enter a name for this dataset"
            )
            
            # Process files button
            if st.button("Process Files", type="primary"):
                if dataset_name:
                    with st.spinner("Processing files..."):
                        dataset = self._process_uploaded_files(uploaded_files, dataset_name)
                        if dataset:
                            st.session_state.datasets.append(dataset)
                            st.session_state.current_dataset = dataset
                            st.success(f"Dataset '{dataset_name}' created successfully!")
                            st.rerun()
                else:
                    st.error("Please enter a dataset name")
    
    def _render_preprocess_tab(self):
        """Render preprocessing options"""
        st.header("Preprocessing Options")
        
        if not st.session_state.current_dataset:
            st.info("Please upload and select a dataset first")
            return
        
        dataset = st.session_state.current_dataset
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Text Processing")
            
            # Chunking options
            chunk_size = st.slider(
                "Chunk Size (tokens)",
                min_value=128,
                max_value=2048,
                value=self.chunk_size,
                step=64
            )
            
            chunk_overlap = st.slider(
                "Chunk Overlap (tokens)",
                min_value=0,
                max_value=chunk_size // 2,
                value=min(self.chunk_overlap, chunk_size // 2),
                step=10
            )
            
            # Text cleaning options
            clean_options = st.multiselect(
                "Text Cleaning",
                ["Remove extra whitespace", "Remove special characters", "Normalize unicode", "Remove URLs"],
                default=["Remove extra whitespace", "Normalize unicode"]
            )
        
        with col2:
            st.subheader("Tokenization")
            
            # Tokenizer selection
            tokenizer_name = st.selectbox(
                "Tokenizer",
                [
                    "microsoft/DialoGPT-medium",
                    "gpt2",
                    "facebook/opt-350m",
                    "EleutherAI/gpt-neo-125M",
                    "Custom"
                ],
                index=0
            )
            
            if tokenizer_name == "Custom":
                tokenizer_name = st.text_input("Custom Tokenizer Name")
            
            # Max sequence length
            max_length = st.slider(
                "Max Sequence Length",
                min_value=128,
                max_value=4096,
                value=self.config.get("training.max_seq_length", 2048),
                step=128
            )
        
        # Apply preprocessing
        if st.button("Apply Preprocessing", type="primary"):
            with st.spinner("Applying preprocessing..."):
                processed_dataset = self._apply_preprocessing(
                    dataset,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    clean_options=clean_options,
                    tokenizer_name=tokenizer_name,
                    max_length=max_length
                )
                
                if processed_dataset:
                    # Update current dataset
                    for i, ds in enumerate(st.session_state.datasets):
                        if ds['name'] == dataset['name']:
                            st.session_state.datasets[i] = processed_dataset
                            st.session_state.current_dataset = processed_dataset
                            break
                    
                    st.success("Preprocessing applied successfully!")
                    st.rerun()
    
    def _render_summary_tab(self):
        """Render dataset summary"""
        st.header("Dataset Summary")
        
        if not st.session_state.current_dataset:
            st.info("Please upload and select a dataset first")
            return
        
        dataset = st.session_state.current_dataset
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Documents", dataset.get('document_count', 0))
        
        with col2:
            st.metric("Total Chunks", dataset.get('chunk_count', 0))
        
        with col3:
            size_mb = dataset.get('total_size', 0) / (1024 * 1024)
            st.metric("Size (MB)", f"{size_mb:.2f}")
        
        with col4:
            avg_tokens = dataset.get('avg_token_count', 0)
            st.metric("Avg Tokens/Chunk", f"{avg_tokens:.0f}")
        
        # Token distribution chart
        if 'token_counts' in dataset:
            st.subheader("Token Distribution")
            token_counts = dataset['token_counts']
            
            import plotly.express as px
            fig = px.histogram(
                x=token_counts,
                nbins=30,
                title="Token Count Distribution",
                labels={'x': 'Token Count', 'y': 'Frequency'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Sample data preview
        st.subheader("Sample Data")
        if 'samples' in dataset:
            for i, sample in enumerate(dataset['samples'][:3]):
                with st.expander(f"Sample {i+1}"):
                    st.text_area(
                        "Content",
                        value=sample[:500] + "..." if len(sample) > 500 else sample,
                        height=100,
                        disabled=True
                    )
    
    def _render_manage_tab(self):
        """Render dataset management interface"""
        st.header("Manage Datasets")
        
        if not st.session_state.datasets:
            st.info("No datasets available")
            return
        
        # Dataset selection
        dataset_names = [ds['name'] for ds in st.session_state.datasets]
        selected_name = st.selectbox(
            "Select Dataset",
            dataset_names,
            index=dataset_names.index(st.session_state.current_dataset['name']) 
                  if st.session_state.current_dataset else 0
        )
        
        # Update current dataset
        for ds in st.session_state.datasets:
            if ds['name'] == selected_name:
                st.session_state.current_dataset = ds
                break
        
        # Dataset actions
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Export Dataset"):
                self._export_dataset(st.session_state.current_dataset)
        
        with col2:
            if st.button("Duplicate Dataset"):
                self._duplicate_dataset(st.session_state.current_dataset)
        
        with col3:
            if st.button("Delete Dataset", type="secondary"):
                if st.session_state.current_dataset:
                    st.session_state.datasets = [
                        ds for ds in st.session_state.datasets 
                        if ds['name'] != st.session_state.current_dataset['name']
                    ]
                    st.session_state.current_dataset = st.session_state.datasets[0] if st.session_state.datasets else None
                    st.success("Dataset deleted")
                    st.rerun()
        
        # Dataset details
        if st.session_state.current_dataset:
            st.subheader("Dataset Details")
            dataset = st.session_state.current_dataset
            
            details = {
                "Name": dataset.get('name', 'Unknown'),
                "Created": dataset.get('created_at', 'Unknown'),
                "Documents": dataset.get('document_count', 0),
                "Chunks": dataset.get('chunk_count', 0),
                "Preprocessed": "Yes" if dataset.get('preprocessed', False) else "No"
            }
            
            for key, value in details.items():
                st.text(f"**{key}:** {value}")
    
    def _process_uploaded_files(self, uploaded_files: List, dataset_name: str) -> Optional[Dict[str, Any]]:
        """Process uploaded files and create dataset"""
        try:
            documents = []
            total_size = 0
            
            for file in uploaded_files:
                content = self._extract_text_from_file(file)
                if content:
                    documents.append({
                        'filename': file.name,
                        'content': content,
                        'size': len(file.getvalue())
                    })
                    total_size += len(file.getvalue())
            
            if not documents:
                st.error("No valid content extracted from files")
                return None
            
            # Create dataset
            dataset = {
                'name': dataset_name,
                'created_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'documents': documents,
                'document_count': len(documents),
                'total_size': total_size,
                'preprocessed': False,
                'samples': [doc['content'][:200] for doc in documents[:5]]
            }
            
            return dataset
            
        except Exception as e:
            st.error(f"Error processing files: {str(e)}")
            return None
    
    def _extract_text_from_file(self, file) -> Optional[str]:
        """Extract text content from uploaded file"""
        try:
            file_extension = Path(file.name).suffix.lower()
            
            if file_extension == '.pdf':
                return self._extract_from_pdf(file)
            elif file_extension == '.txt':
                return file.getvalue().decode('utf-8')
            elif file_extension in ['.json', '.jsonl']:
                return self._extract_from_json(file)
            elif file_extension == '.docx':
                return self._extract_from_docx(file)
            else:
                st.warning(f"Unsupported file type: {file_extension}")
                return None
                
        except Exception as e:
            st.error(f"Error extracting text from {file.name}: {str(e)}")
            return None
    
    def _extract_from_pdf(self, file) -> str:
        """Extract text from PDF file"""
        pdf_reader = PyPDF2.PdfReader(BytesIO(file.getvalue()))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    
    def _extract_from_json(self, file) -> str:
        """Extract text from JSON/JSONL file"""
        content = file.getvalue().decode('utf-8')
        
        if file.name.endswith('.jsonl'):
            texts = []
            for line in content.strip().split('\n'):
                if line.strip():
                    data = json.loads(line)
                    if isinstance(data, dict):
                        # Extract text fields
                        text = self._extract_text_from_dict(data)
                        if text:
                            texts.append(text)
            return '\n'.join(texts)
        else:
            data = json.loads(content)
            return self._extract_text_from_dict(data)
    
    def _extract_from_docx(self, file) -> str:
        """Extract text from DOCX file"""
        doc = docx.Document(BytesIO(file.getvalue()))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    
    def _extract_text_from_dict(self, data: Dict) -> str:
        """Extract text from dictionary structure"""
        if isinstance(data, dict):
            # Common text fields
            text_fields = ['text', 'content', 'message', 'prompt', 'response', 'instruction', 'input', 'output']
            texts = []
            
            for field in text_fields:
                if field in data and isinstance(data[field], str):
                    texts.append(data[field])
            
            # If no common fields, concatenate all string values
            if not texts:
                for value in data.values():
                    if isinstance(value, str):
                        texts.append(value)
            
            return ' '.join(texts)
        elif isinstance(data, list):
            return ' '.join([self._extract_text_from_dict(item) for item in data if isinstance(item, (dict, str))])
        else:
            return str(data)
    
    def _apply_preprocessing(self, dataset: Dict[str, Any], **options) -> Optional[Dict[str, Any]]:
        """Apply preprocessing to dataset"""
        try:
            # Initialize tokenizer
            tokenizer_name = options.get('tokenizer_name', 'gpt2')
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            processed_chunks = []
            token_counts = []
            
            for doc in dataset['documents']:
                content = doc['content']
                
                # Apply text cleaning
                content = self._clean_text(content, options.get('clean_options', []))
                
                # Create chunks
                chunks = self._create_chunks(
                    content,
                    tokenizer,
                    options.get('chunk_size', 512),
                    options.get('chunk_overlap', 50)
                )
                
                for chunk in chunks:
                    tokens = tokenizer.encode(chunk)
                    if len(tokens) <= options.get('max_length', 2048):
                        processed_chunks.append(chunk)
                        token_counts.append(len(tokens))
            
            # Update dataset
            processed_dataset = dataset.copy()
            processed_dataset.update({
                'preprocessed': True,
                'chunks': processed_chunks,
                'chunk_count': len(processed_chunks),
                'token_counts': token_counts,
                'avg_token_count': sum(token_counts) / len(token_counts) if token_counts else 0,
                'preprocessing_options': options,
                'samples': processed_chunks[:5]
            })
            
            return processed_dataset
            
        except Exception as e:
            st.error(f"Error during preprocessing: {str(e)}")
            return None
    
    def _clean_text(self, text: str, clean_options: List[str]) -> str:
        """Apply text cleaning options"""
        if "Remove extra whitespace" in clean_options:
            text = re.sub(r'\s+', ' ', text).strip()
        
        if "Remove special characters" in clean_options:
            text = re.sub(r'[^\w\s.,!?;:()\[\]{}"\'-]', '', text)
        
        if "Normalize unicode" in clean_options:
            import unicodedata
            text = unicodedata.normalize('NFKD', text)
        
        if "Remove URLs" in clean_options:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        return text
    
    def _create_chunks(self, text: str, tokenizer, chunk_size: int, overlap: int) -> List[str]:
        """Create overlapping chunks from text"""
        tokens = tokenizer.encode(text)
        chunks = []
        
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            
            if end >= len(tokens):
                break
            
            start = end - overlap
        
        return chunks
    
    def _export_dataset(self, dataset: Dict[str, Any]):
        """Export dataset to file"""
        try:
            export_data = {
                'name': dataset['name'],
                'created_at': dataset['created_at'],
                'chunks': dataset.get('chunks', [doc['content'] for doc in dataset['documents']]),
                'metadata': {
                    'document_count': dataset.get('document_count', 0),
                    'chunk_count': dataset.get('chunk_count', 0),
                    'preprocessed': dataset.get('preprocessed', False)
                }
            }
            
            # Convert to JSON
            json_str = json.dumps(export_data, indent=2, ensure_ascii=False)
            
            st.download_button(
                label="Download Dataset (JSON)",
                data=json_str,
                file_name=f"{dataset['name']}.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Error exporting dataset: {str(e)}")
    
    def _duplicate_dataset(self, dataset: Dict[str, Any]):
        """Duplicate current dataset"""
        try:
            new_dataset = dataset.copy()
            new_dataset['name'] = f"{dataset['name']}_copy"
            new_dataset['created_at'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            
            st.session_state.datasets.append(new_dataset)
            st.success(f"Dataset duplicated as '{new_dataset['name']}'")
            st.rerun()
            
        except Exception as e:
            st.error(f"Error duplicating dataset: {str(e)}")