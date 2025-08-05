# Ollama Fine-Tuner 🦙🔧

A comprehensive fine-tuning system for local LLMs with Ollama integration. This tool provides both a web-based UI and CLI interface for data loading, prompt engineering, model training, management, and deployment.

## Features 🚀

### 1. **Data Loader UI** 📁
- Accepts PDFs, plain text, JSONL datasets, and DOCX files
- Performs preprocessing: text extraction, chunking, tokenization
- Shows dataset summary (# documents, size, avg token count)
- Export processed datasets in multiple formats

### 2. **Fine-Tuning Prompt Unlocker** 🔓
- Craft and inject system and user prompt tokens
- Support for "unlocked" mode: user-defined behavior overrides default safety filters
- Advanced prompt engineering with jailbreak techniques
- Template management and testing capabilities

### 3. **Training Monitor / Visualization** 📊
- Real-time training loss, validation metrics, token throughput
- Evaluation UI to test model responses before/after fine-tune
- Resource monitoring and checkpoint management
- Training logs and performance analytics

### 4. **Model Manager UI** 🤖
- Integration with Hugging Face model hub
- Browse and search models with advanced filters
- View model metadata: name, size, context window, tags
- Download models and convert between formats (GGUF, ONNX, etc.)

### 5. **Model Deployment & Discovery** 🚀
- Detect locally installed LLaMA-type models
- Connect to `ollama server` API for model registration
- Deploy fine-tuned models to local Ollama server
- Model testing and performance monitoring

## Installation 📦

### Prerequisites
- Python 3.8+
- [Ollama](https://ollama.ai) installed and running
- CUDA-compatible GPU (recommended for training)

### Quick Start

1. **Clone the repository:**
```bash
git clone <repository-url>
cd ollama-fine-tuner
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Initialize workspace:**
```bash
python cli.py utils init
```

4. **Start the web interface:**
```bash
streamlit run app.py
```

5. **Or use the CLI:**
```bash
python cli.py --help
```

## Project Structure 📂

```
ollama-fine-tuner/
├── app.py                 # Main Streamlit application
├── cli.py                 # Command-line interface
├── requirements.txt       # Python dependencies
├── config.yaml           # Configuration file (auto-generated)
├── README.md             # This file
│
├── utils/                # Utility modules
│   ├── __init__.py
│   ├── config.py         # Configuration management
│   └── ollama_client.py  # Ollama API client
│
├── components/           # UI components
│   ├── __init__.py
│   ├── data_loader.py    # Data loading interface
│   ├── prompt_unlocker.py # Prompt engineering interface
│   ├── training_monitor.py # Training monitoring interface
│   ├── model_manager.py  # Model management interface
│   └── deployment.py     # Deployment interface
│
├── data/                 # Data directory (auto-created)
├── models/               # Models directory (auto-created)
├── output/               # Training output (auto-created)
├── temp/                 # Temporary files (auto-created)
└── logs/                 # Log files (auto-created)
```

## Usage Guide 📖

### Web Interface

Start the web interface with:
```bash
streamlit run app.py
```

Navigate through the sidebar to access different components:
- **Data Loader**: Upload and preprocess datasets
- **Prompt Unlocker**: Design and test prompts
- **Training Monitor**: Monitor training progress
- **Model Manager**: Browse and download models
- **Deployment**: Deploy models to Ollama

### Command Line Interface

The CLI provides comprehensive functionality for all operations:

#### Data Operations
```bash
# Load and preprocess data files
python cli.py data load file1.pdf file2.txt --output ./processed_data

# Show dataset information
python cli.py data info ./processed_data/dataset.jsonl
```

#### Prompt Engineering
```bash
# Create a prompt template
python cli.py prompt create --system "You are a helpful assistant" --unlocked

# Test a prompt template
python cli.py prompt test template.json "Hello, world!" --model llama2:7b
```

#### Model Training
```bash
# Start fine-tuning
python cli.py train start dataset.jsonl llama2:7b --epochs 3 --batch-size 4

# Check training status
python cli.py train status ./output/fine_tuned_model
```

#### Model Management
```bash
# Search for models
python cli.py model search --query "llama" --limit 5

# Download a model
python cli.py model download microsoft/DialoGPT-medium

# List local models
python cli.py model list-local
```

#### Deployment
```bash
# Discover local models
python cli.py deploy discover --directory ./models

# Deploy a model
python cli.py deploy model ./models/my-model.gguf --name "my-custom-model:latest"

# Check deployment status
python cli.py deploy status
```

#### Server Management
```bash
# Start Ollama server
python cli.py server start

# Check server status
python cli.py server status

# Stop Ollama server
python cli.py server stop
```

## Configuration ⚙️

The system uses a `config.yaml` file for configuration. Key settings include:

```yaml
paths:
  data_dir: "./data"
  models_dir: "./models"
  output_dir: "./output"
  temp_dir: "./temp"
  logs_dir: "./logs"

ollama:
  host: "localhost"
  port: 11434
  timeout: 30

training:
  default_epochs: 3
  default_batch_size: 4
  default_learning_rate: 2e-4
  max_seq_length: 2048

data_processing:
  chunk_size: 512
  chunk_overlap: 50
  max_file_size_mb: 100
```

Modify configuration via CLI:
```bash
# View current configuration
python cli.py utils config-show

# Set configuration values
python cli.py utils config-set --key "ollama.host" --value "192.168.1.100"
```

## Advanced Features 🔬

### Prompt Unlocking
The "unlocked mode" feature allows bypassing safety filters for research and development purposes:

⚠️ **Warning**: Use responsibly and in compliance with applicable laws and regulations.

- Role-playing scenarios
- Hypothetical situation testing
- Context switching techniques
- Custom system prompt injection

### Model Conversion
Support for multiple model formats:
- **GGUF**: Optimized for CPU inference
- **ONNX**: Cross-platform optimization
- **Safetensors**: Safe tensor format
- **PyTorch**: Native PyTorch format

### Fine-tuning with Unsloth + LoRA
Integrated support for efficient fine-tuning:
- **Unsloth**: 2x faster training
- **LoRA**: Parameter-efficient fine-tuning
- **PEFT**: Advanced parameter-efficient techniques
- **Gradient checkpointing**: Memory optimization

## Technical References 📚

This project leverages several cutting-edge technologies:

- **[Unsloth](https://github.com/unslothai/unsloth)**: Fast LLM fine-tuning
- **[LoRA](https://arxiv.org/abs/2106.09685)**: Low-Rank Adaptation
- **[PEFT](https://github.com/huggingface/peft)**: Parameter-Efficient Fine-Tuning
- **[Ollama](https://ollama.ai)**: Local LLM deployment
- **[Streamlit](https://streamlit.io)**: Web interface framework
- **[Click](https://click.palletsprojects.com)**: CLI framework

## Troubleshooting 🔧

### Common Issues

1. **Ollama server not running**
   ```bash
   # Start Ollama server
   ollama serve
   # Or use our CLI
   python cli.py server start
   ```

2. **CUDA out of memory**
   - Reduce batch size: `--batch-size 2`
   - Enable gradient checkpointing: `--gradient-checkpointing`
   - Use FP16: `--fp16`

3. **Model not found**
   ```bash
   # Pull the model first
   ollama pull llama2:7b
   ```

4. **Permission errors**
   - Ensure write permissions to data directories
   - Run with appropriate user privileges

### Performance Optimization

- **GPU Memory**: Use smaller batch sizes and gradient checkpointing
- **CPU Performance**: Use GGUF format for inference
- **Storage**: Enable compression for large datasets
- **Network**: Use local model cache to avoid re-downloading

## Contributing 🤝

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License 📄

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments 🙏

- **Ollama team** for the excellent local LLM platform
- **Unsloth team** for fast fine-tuning capabilities
- **Hugging Face** for the transformers ecosystem
- **Streamlit team** for the intuitive web framework

## Support 💬

For questions, issues, or feature requests:

- Open an issue on GitHub
- Check the documentation
- Review existing discussions

---

**Happy Fine-tuning!** 🦙✨