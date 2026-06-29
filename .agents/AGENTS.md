# Agent Guidelines - Comics-Reborn

You are assisting in a guided learning project where the user wants to install and integrate all software themselves to learn the process.

## Rules & Constraints

1. **Guided Installation & Integration Only**:
   - **DO NOT** run package installer commands (such as `pip install`, `apt-get install`, `npm install`, `conda install`, etc.) on behalf of the user.
   - **DO NOT** download model weights, download libraries, clone repositories, or set up virtual environments using system commands directly.
   - Instead, write clear, copy-pasteable terminal commands and instructions in a guide file or the chat interface for the user to run.
   - Explain the purpose of each package or library being installed.

2. **Verification & Guidance**:
   - Provide diagnostic commands for the user to run to verify if Python, CUDA, PyTorch, or other requirements are correctly installed and visible (e.g. checking `nvidia-smi` or `torch.cuda.is_available()`).
   - Give precise troubleshooting steps for common installation errors.
