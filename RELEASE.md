# Release Notes

## Version 1.0.0 - First Stable Release

**Release Date:** July 18, 2025

### 🎉 Initial Stable Release

This is the first stable release of the Oriane Extraction SDK for Python. This release marks the foundation for GPU-accelerated video processing with frame extraction, deduplication, and embedding inference capabilities.

### ✨ Key Features

- **GPU-Accelerated Processing**: Optimized for CUDA-enabled GPUs with automatic fallback to CPU
- **Frame Extraction**: Efficient video frame extraction with configurable parameters
- **Deduplication**: Advanced frame deduplication using perceptual hashing and similarity detection
- **Embedding Inference**: Support for various embedding models for frame analysis
- **Border Crop Processing**: Intelligent border detection and cropping capabilities
- **Comprehensive Testing**: Full test coverage including unit and integration tests
- **Environment Configuration**: Flexible configuration management via .env files
- **Error Handling**: Robust error handling with custom exceptions

### 🏗️ Architecture

- **Core Pipeline**: Modular processing pipeline with configurable processors
- **Processor System**: Extensible processor architecture for custom processing steps
- **Configuration Management**: Centralized configuration with validation
- **GPU Memory Management**: Efficient GPU memory handling and cleanup

### 📦 Installation

```bash
pip install oriane-extraction-sdk
```

### 🔧 Development Setup

```bash
pip install -e ".[dev,test]"
```

### 📋 Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended)
- OpenCV 4.5.0+
- PyTorch 1.9.0+
- Transformers 4.20.0+

### 🧪 Testing

This release includes comprehensive test coverage:
- Unit tests for all core components
- Integration tests for full pipeline workflows
- GPU and CPU compatibility testing

### 📝 Documentation

- Complete API documentation
- Usage examples and tutorials
- Configuration guide
- Troubleshooting guide

### 🚀 Future Roadmap

Future development will continue on the `dev` branch with the following planned features:
- Enhanced model support
- Performance optimizations
- Additional processor types
- Advanced configuration options
- Streaming capabilities

### 🙏 Acknowledgments

This release represents the culmination of extensive development and testing to provide a stable, production-ready SDK for video processing workflows.

---

**Author:** Alex Colls  
**Contact:** alex@oriane.xyz  
**Repository:** https://github.com/yourusername/OrianeExtractionSDK-python
