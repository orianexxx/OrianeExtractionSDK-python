# Testing Guide for OrianeExtractionSDK

This document provides guidance on how to run, modify, and understand the unit tests for the OrianeExtractionSDK.

## Overview

The OrianeExtractionSDK utilizes the `pytest` framework for running tests. The tests are designed to ensure the correctness of the SDK configuration and initialization processes.

### Key Testing Areas:
1. **SDK Configuration**
   - Default and custom configurations
   - Loading configurations from environment files and variables
   - Configuration validation

2. **SDK Initialization**
   - Initialization with different configurations
   - Processor setup and error handling
   - Retrieval of processing statistics

3. **Error Handling**
   - Handling of invalid configurations and environment files

## Test Structure

- Tests are located in the `tests/` directory. Specifically, unit tests for configuration and initialization are in `test_unit_config.py`.
- The file follows a structure that includes separate classes for configuration, initialization, and error handling tests.
- Mocking and patching are used to isolate unit tests from external dependencies.

## Running Tests

1. **Running All Tests**
   ```bash
   pytest tests/
   ```

2. **Running Specific Tests**
   You can target specific test files or individual tests using:
   ```bash
   pytest tests/test_unit_config.py
   pytest tests/test_unit_config.py::TestSDKConfig::test_default_config_creation
   ```

3. **Test Output**
   - Use `-v` for verbose output.
   - Use `--maxfail=NUM` to stop after NUM failures.

## Modifying Tests

- To add new tests, extend existing test classes or add new ones.
- Use the `pytest` fixtures for setting up common test data and states.
- The `unittest.mock` library is available for mocking dependencies and isolating code.

## Additional Testing Guidance

- Ensure that new tests cover edge cases and handle unexpected input gracefully.
- Maintain clarity and readability in test names and assertions.
- Keep an eye on test execution time; optimize tests that are unnecessarily slow.

---
