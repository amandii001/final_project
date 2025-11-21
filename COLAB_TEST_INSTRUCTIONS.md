# Running Tests in Google Colab

## Quick Start

### Option 1: Run directly in a Colab cell

```python
# Install pytest if not already installed
!pip install pytest

# Run the tests
!pytest test_predict.py -v --tb=short
```

### Option 2: Use the test runner script

```python
# Install pytest if not already installed
!pip install pytest

# Run using the test runner
!python run_tests_colab.py
```

### Option 3: Run in a Python cell

```python
import pytest
import sys

# Run tests programmatically
exit_code = pytest.main(["-v", "--tb=short", "test_predict.py"])
sys.exit(exit_code)
```

## Test Coverage

The test suite covers:

1. ✅ **Initialization** - With and without class names file
2. ✅ **Frame Preprocessing** - Image resizing and normalization
3. ✅ **Human Detection** - With and without pose landmarks
4. ✅ **Angle Calculation** - Geometric angle computation
5. ✅ **Rule-Based Detection** - Arm_Raise and Squats detection
6. ✅ **Posture Correctness** - Validation for both postures
7. ✅ **Video Analysis** - Full video processing pipeline
8. ✅ **Image Analysis** - Single image processing
9. ✅ **Error Handling** - Invalid file paths

## Expected Output

All tests should pass with output like:

```
test_predict.py::TestPosturePredictor::test_init_with_default_classes PASSED
test_predict.py::TestPosturePredictor::test_init_with_class_names_file PASSED
test_predict.py::TestPosturePredictor::test_preprocess_frame PASSED
...
```

## Notes

- Tests use mocks for TensorFlow and MediaPipe, so no actual model files are needed
- All tests are designed to pass without external dependencies
- Tests create temporary files that are automatically cleaned up

