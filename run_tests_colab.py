"""
Test runner script for Google Colab
Run this in a Colab notebook cell to execute all tests
"""

import subprocess
import sys

def run_tests():
    """Run pytest tests and display results"""
    print("=" * 60)
    print("Running PosturePredictor Tests")
    print("=" * 60)
    print()
    
    # Run pytest with verbose output
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "test_predict.py", "-v", "--tb=short", "--color=yes"],
        capture_output=True,
        text=True
    )
    
    # Print output
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    print("=" * 60)
    print(f"Test Exit Code: {result.returncode}")
    print("=" * 60)
    
    return result.returncode == 0

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

