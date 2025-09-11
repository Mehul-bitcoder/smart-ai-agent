#!/usr/bin/env python3
"""
Download GGUF Model Script
Downloads a working GGUF model from multiple reliable sources
"""

import os
import sys
import requests
from pathlib import Path

def download_model(url, filename, target_dir):
    """Download model from URL"""
    target_path = Path(target_dir) / filename
    
    print(f"🚀 Downloading from: {url}")
    print(f"📁 Target: {target_path}")
    
    try:
        response = requests.get(url, stream=True, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/octet-stream'
        })
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(target_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r📥 Progress: {percent:.1f}% ({downloaded}/{total_size} bytes)", end='', flush=True)
        
        print(f"\n✅ Download completed: {target_path}")
        print(f"📊 File size: {target_path.stat().st_size / (1024**3):.2f} GB")
        return True
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        if target_path.exists():
            target_path.unlink()  # Remove partial file
        return False

def main():
    # Create models directory if it doesn't exist
    target_dir = Path("models-llama")
    target_dir.mkdir(exist_ok=True)
    
    # List of reliable model sources to try
    model_sources = [
        {
            "name": "Llama-3.1-8B-Instruct-Q4_K_M (TheBloke - Most Reliable)",
            "url": "https://huggingface.co/TheBloke/Llama-3.1-8B-Instruct-GGUF/resolve/main/llama-3.1-8b-instruct.Q4_K_M.gguf",
            "filename": "llama-3.1-8b-instruct.Q4_K_M.gguf"
        },
        {
            "name": "Llama-3.1-8B-Instruct-Q5_K_M (TheBloke - High Quality)",
            "url": "https://huggingface.co/TheBloke/Llama-3.1-8B-Instruct-GGUF/resolve/main/llama-3.1-8b-instruct.Q5_K_M.gguf",
            "filename": "llama-3.1-8b-instruct.Q5_K_M.gguf"
        },
        {
            "name": "Llama-3.1-8B-Instruct-Q4_0 (TheBloke - Fast)",
            "url": "https://huggingface.co/TheBloke/Llama-3.1-8B-Instruct-GGUF/resolve/main/llama-3.1-8b-instruct.Q4_0.gguf",
            "filename": "llama-3.1-8b-instruct.Q4_0.gguf"
        },
        {
            "name": "Llama-3.1-8B-Instruct-Q3_K_M (TheBloke - Very Fast)",
            "url": "https://huggingface.co/TheBloke/Llama-3.1-8B-Instruct-GGUF/resolve/main/llama-3.1-8b-instruct.Q3_K_M.gguf",
            "filename": "llama-3.1-8b-instruct.Q3_K_M.gguf"
        }
    ]
    
    print("🔍 GGUF Model Downloader")
    print("=" * 50)
    print("This script will try multiple reliable model sources")
    print("to get a working GGUF model for your system.")
    print()
    
    # Try each source until one works
    for i, source in enumerate(model_sources, 1):
        print(f"\n📋 Source {i}: {source['name']}")
        print("-" * 40)
        
        if download_model(source['url'], source['filename'], target_dir):
            print(f"\n🎉 SUCCESS! Model downloaded: {source['filename']}")
            print(f"📍 Location: {target_dir / source['filename']}")
            
            # Update the test script to use this model
            update_test_script(source['filename'])
            return True
        else:
            print(f"❌ Failed to download from source {i}")
            continue
    
    print("\n💥 All download sources failed!")
    print("Please check your internet connection and try again.")
    return False

def update_test_script(filename):
    """Update the test script to use the new model"""
    test_file = Path("tests/test_gguf_unified_analysis.py")
    
    if not test_file.exists():
        print("⚠️ Test script not found, skipping update")
        return
    
    try:
        # Read the test file
        with open(test_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Update the model path
        old_path = 'models-llama/Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf'
        new_path = f'models-llama/{filename}'
        
        if old_path in content:
            content = content.replace(old_path, new_path)
            
            # Also update the print statement
            old_print = 'Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf'
            new_print = filename
            content = content.replace(old_print, new_print)
            
            # Write back to file
            with open(test_file, 'w', encoding='utf-8') as f:
                f.write(content)
            
            print(f"✅ Updated test script to use: {filename}")
        else:
            print("⚠️ Could not find model path in test script")
            
    except Exception as e:
        print(f"⚠️ Failed to update test script: {e}")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
