#!/usr/bin/env python3
"""
FloodML Setup Script
This script helps users set up the FloodML environment and dependencies.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

def check_python_version():
    """Check if Python version is compatible."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major != 3 or version.minor < 8:
        print("❌ ERROR: Python 3.8 or higher is required")
        print("Please upgrade your Python version and try again")
        return False
    
    print("✅ Python version is compatible")
    return True

def check_pip():
    """Check if pip is available."""
    print_header("Checking pip")
    
    try:
        result = subprocess.run([sys.executable, '-m', 'pip', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ pip is available: {result.stdout.strip()}")
            return True
        else:
            print("❌ pip is not working properly")
            return False
    except Exception as e:
        print(f"❌ pip check failed: {str(e)}")
        return False

def create_virtual_environment():
    """Create a virtual environment."""
    print_header("Creating Virtual Environment")
    
    venv_path = Path(".venv")
    
    if venv_path.exists():
        print("📁 Virtual environment already exists")
        return True
    
    try:
        print("Creating virtual environment...")
        subprocess.run([sys.executable, '-m', 'venv', 'venv'], check=True)
        print("✅ Virtual environment created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {str(e)}")
        return False

def get_venv_python():
    """Get the path to Python in the virtual environment."""
    if os.name == 'nt':  # Windows
        return Path(".venv/Scripts/python.exe")
    else:  # Unix/Linux/macOS
        return Path("venv/bin/python")

def install_dependencies():
    """Install required dependencies."""
    print_header("Installing Dependencies")
    
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    venv_python = get_venv_python()
    
    try:
        print("Installing packages from requirements.txt...")
        subprocess.run([str(venv_python), '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {str(e)}")
        return False

def create_directory_structure():
    """Create necessary directories."""
    print_header("Creating Directory Structure")
    
    directories = [
        "data",
        "models", 
        "logs",
        "processed_satellite_images",
        "static",
        "templates"
    ]
    
    for directory in directories:
        dir_path = Path(directory)
        dir_path.mkdir(exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    print("✅ Directory structure created")
    return True

def setup_environment_file():
    """Set up environment configuration file."""
    print_header("Setting up Environment Configuration")
    
    env_example = Path(".env.example")
    env_file = Path(".env")
    
    if not env_example.exists():
        print("❌ .env.example file not found")
        return False
    
    if env_file.exists():
        print("📄 .env file already exists")
        response = input("Do you want to overwrite it? (y/N): ").lower()
        if response != 'y':
            print("⏭️  Skipping .env file creation")
            return True
    
    try:
        shutil.copy(env_example, env_file)
        print(f"✅ Created .env file from template")
        print("\n📝 IMPORTANT: Please edit the .env file and add your API keys:")
        print("   - WEATHER_API_KEY: Get from https://www.visualcrossing.com/weather-api")
        print("   - HERE_API_KEY: Get from https://developer.here.com/")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env file: {str(e)}")
        return False

def run_initial_tests():
    """Run basic tests to ensure setup is working."""
    print_header("Running Initial Tests")
    
    venv_python = get_venv_python()
    
    # Test imports
    test_imports = [
        "flask",
        "pandas",
        "sklearn", 
        "requests",
        "beautifulsoup4"
    ]
    
    for package in test_imports:
        try:
            result = subprocess.run([str(venv_python), '-c', f'import {package}'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ {package} import successful")
            else:
                print(f"❌ {package} import failed")
                return False
        except Exception as e:
            print(f"❌ Error testing {package}: {str(e)}")
            return False
    
    print("✅ All import tests passed")
    return True

def print_next_steps():
    """Print next steps for the user."""
    print_header("Setup Complete - Next Steps")
    
    print("🎉 FloodML setup completed successfully!")
    print("\nNext steps:")
    
    print("\n1. 📝 Configure API Keys:")
    print("   - Edit the .env file")
    print("   - Add your WEATHER_API_KEY from Visual Crossing Weather API")
    print("   - Add your HERE_API_KEY from HERE Developer Portal")
    
    print("\n2. 🚀 Run the pipeline:")
    if os.name == 'nt':  # Windows
        print("   venv\\Scripts\\python run_pipeline.py")
    else:  # Unix/Linux/macOS
        print("   ./venv/bin/python run_pipeline.py")
    
    print("\n3. 🌐 Start the web application:")
    if os.name == 'nt':  # Windows
        print("   venv\\Scripts\\python app.py")
    else:  # Unix/Linux/macOS  
        print("   ./venv/bin/python app.py")
    
    print("\n4. 🔍 Open your browser:")
    print("   http://localhost:5000")
    
    print("\n📚 Additional commands:")
    print("   - Run data collection only: python run_pipeline.py --skip-model-training")
    print("   - Run training only: python run_pipeline.py --skip-data-collection")
    print("   - Help: python run_pipeline.py --help")
    
    print("\n📖 Documentation:")
    print("   - Check README.md for detailed information")
    print("   - View logs in the 'logs' directory")

def main():
    """Main setup function."""
    print("🌊 FloodML Setup Script")
    print("This script will set up the FloodML environment for you")
    
    # Check prerequisites
    if not check_python_version():
        return 1
    
    if not check_pip():
        return 1
    
    # Setup steps
    steps = [
        ("Create Virtual Environment", create_virtual_environment),
        ("Create Directory Structure", create_directory_structure),
        ("Setup Environment File", setup_environment_file),
        ("Run Initial Tests", run_initial_tests)
    ]
    
    for step_name, step_function in steps:
        if not step_function():
            print(f"\n❌ Setup failed at step: {step_name}")
            print("Please check the error messages above and try again")
            return 1
    
    # Print success message and next steps
    print_next_steps()
    return 0

if __name__ == "__main__":
    sys.exit(main())