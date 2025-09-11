# Useful commands

python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000


# 1. Create and activate venv
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install all packages
pip install -r requirements.txt

# 3. Install CUDA-enabled llama-cpp-python
pip install llama-cpp-python --extra-index-url https://jllllll.github.io/llama-cpp-python-cuBLAS-wheels/AVX2/cu12