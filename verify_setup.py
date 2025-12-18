#!/usr/bin/env python
"""
Setup verification script for the Streamlit dashboard.

Checks:
- Python version compatibility
- Required packages installed
- Model files present
- Device availability (GPU/MPS/CPU)
- Model loading capability
"""

import sys
from pathlib import Path

def check_python_version():
    """Check Python version."""
    print("🐍 Python Version Check...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"   ✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ❌ Python {version.major}.{version.minor} (requires 3.8+)")
        return False


def check_packages():
    """Check if required packages are installed."""
    print("\n📦 Package Check...")
    
    required = [
        "streamlit",
        "torch",
        "transformers",
        "datasets",
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "sklearn",
    ]
    
    optional = ["lime", "hvplot", "panel"]
    
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} (missing)")
            missing.append(package)
    
    print("\n   Optional packages:")
    for package in optional:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ⚠️  {package} (not installed, some features may be limited)")
    
    if missing:
        print(f"\n   ⚠️  Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False
    
    return True


def check_model_files():
    """Check if model files exist."""
    print("\n🤖 Model Files Check...")
    
    model_path = Path(__file__).parent / "models" / "sentiment_classifier_final"
    
    if not model_path.exists():
        print(f"   ❌ Model directory not found at {model_path}")
        return False
    
    required_files = ["config.json", "model.safetensors", "tokenizer.json"]
    
    all_exist = True
    for file in required_files:
        file_path = model_path / file
        if file_path.exists():
            size = file_path.stat().st_size / (1024 * 1024)  # Size in MB
            print(f"   ✅ {file} ({size:.1f} MB)")
        else:
            print(f"   ❌ {file} (missing)")
            all_exist = False
    
    return all_exist


def check_device():
    """Check available devices."""
    print("\n⚡ Device Check...")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            print(f"   ✅ CUDA available: {device_name}")
            return True
        
        elif torch.backends.mps.is_available():
            print("   ✅ MPS (Metal Performance Shaders) available")
            return True
        
        else:
            print("   ⚠️  Using CPU (slower inference)")
            return True
    
    except Exception as e:
        print(f"   ❌ Error checking device: {str(e)}")
        return False


def check_model_loading():
    """Test model loading."""
    print("\n🔧 Model Loading Test...")
    
    try:
        from utils import load_model_and_tokenizer
        
        print("   Loading model... (this may take 10-30 seconds)")
        model, tokenizer, device = load_model_and_tokenizer()
        
        print(f"   ✅ Model loaded successfully")
        print(f"   ✅ Device: {device}")
        print(f"   ✅ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return True
    
    except Exception as e:
        print(f"   ❌ Error loading model: {str(e)}")
        return False


def test_prediction():
    """Test a simple prediction."""
    print("\n🧪 Prediction Test...")
    
    try:
        from utils import predict_sentiment
        
        test_text = "This is a great hotel!"
        print(f'   Testing: "{test_text}"')
        
        result = predict_sentiment(test_text)
        
        print(f"   ✅ Prediction successful")
        print(f"   Sentiment: {result['sentiment']}")
        print(f"   Confidence: {result['confidence']:.1%}")
        
        return True
    
    except Exception as e:
        print(f"   ❌ Error during prediction: {str(e)}")
        return False


def main():
    """Run all checks."""
    print("=" * 60)
    print("🏨 Hotel Review Sentiment Analysis - Setup Verification")
    print("=" * 60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_packages),
        ("Model Files", check_model_files),
        ("Device Availability", check_device),
        ("Model Loading", check_model_loading),
        ("Prediction Test", test_prediction),
    ]
    
    results = []
    
    for check_name, check_func in checks:
        try:
            results.append((check_name, check_func()))
        except Exception as e:
            print(f"   ❌ Unexpected error: {str(e)}")
            results.append((check_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Setup Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for check_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {check_name}")
    
    print("=" * 60)
    
    if passed == total:
        print(f"\n✅ All checks passed! ({passed}/{total})")
        print("\nYou're ready to run the dashboard:")
        print("  $ streamlit run app.py")
        return 0
    else:
        print(f"\n⚠️  {total - passed} check(s) failed. ({passed}/{total})")
        print("\nPlease address the issues above and try again.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
