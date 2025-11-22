# Contributing to ImaginAIry

Thank you for your interest in contributing to ImaginAIry! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Submitting Changes](#submitting-changes)
- [Release Process](#release-process)

## Code of Conduct

Please be respectful and considerate in all interactions. We're building a welcoming community for AI image generation enthusiasts.

## Getting Started

### Prerequisites

- Python 3.8 or higher (3.10 recommended)
- pyenv and pyenv-virtualenv (recommended)
- Git
- CUDA-capable GPU with 11GB+ VRAM (optional but recommended)
- On macOS: Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)

### Finding Issues to Work On

- Check the [GitHub Issues](https://github.com/brycedrennan/imaginAIry/issues) page
- Look for issues labeled `good first issue` or `help wanted`
- Feel free to ask questions on existing issues

## Development Setup

1. **Clone the repository:**

```bash
git clone https://github.com/brycedrennan/imaginAIry.git
cd imaginAIry
```

2. **Set up development environment:**

```bash
make init
```

This will:
- Install Python 3.10.10 via pyenv
- Create a virtual environment
- Install all dependencies
- Install the package in editable mode

3. **Verify installation:**

```bash
pytest
```

### Alternative Setup (without pyenv)

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip pip-tools
pip-sync requirements-dev.txt
pip install -e .
```

## How to Contribute

### Reporting Bugs

When reporting bugs, please include:

1. **Clear description** of the issue
2. **Steps to reproduce** the problem
3. **Expected behavior** vs actual behavior
4. **Environment details:**
   - OS and version
   - Python version
   - ImaginAIry version
   - GPU model (if applicable)
5. **Error messages** and stack traces
6. **Example code** that demonstrates the issue

### Suggesting Features

Feature requests are welcome! Please:

1. Check if the feature already exists or is planned
2. Describe the use case and benefits
3. Provide examples of how it would work
4. Consider implementation complexity

### Contributing Code

1. **Fork the repository**
2. **Create a feature branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
4. **Write tests** for new functionality
5. **Run tests and linting:**
   ```bash
   make test
   make lint
   ```
6. **Format code:**
   ```bash
   make autoformat
   ```
7. **Commit your changes** (see commit guidelines below)
8. **Push to your fork**
9. **Create a Pull Request**

## Coding Standards

### Python Style

We follow [PEP 8](https://pep8.org/) with some modifications:

- **Line length:** 100 characters (black default)
- **Imports:** Sorted with isort
- **Formatting:** Automated with black
- **Linting:** pylama (pylint + pycodestyle + pyflakes + mypy)

### Code Formatting

All code is formatted with `black` and `isort`:

```bash
make autoformat
```

This will:
1. Remove unused imports (pycln)
2. Fix common issues (ruff)
3. Format code (black)
4. Sort imports (isort)

### Linting

Before submitting, ensure your code passes linting:

```bash
make lint
```

This runs pylama with configured rules (see `tox.ini`).

### Type Hints

- Add type hints to all new public functions
- Use `from typing import ...` for complex types
- Enable mypy checking where possible

Example:

```python
from typing import Optional, List, Generator
from imaginairy.schema import ImaginePrompt, ImagineResult

def imagine(
    prompts: List[ImaginePrompt],
    precision: str = "autocast",
) -> Generator[ImagineResult, None, None]:
    """Generate images from prompts."""
    ...
```

### Docstrings

Use Google-style docstrings for all public functions and classes:

```python
def my_function(param1: str, param2: int) -> bool:
    """
    Brief description of function.

    Longer description if needed, explaining what the function does,
    why it exists, and any important details.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When param1 is invalid
        RuntimeError: When operation fails

    Example:
        >>> result = my_function("test", 42)
        >>> print(result)
        True
    """
    ...
```

### File Organization

- Keep files focused and under 500 lines when possible
- Group related functionality together
- Use `__init__.py` to expose public APIs
- Put vendored code in `imaginairy/vendored/`

## Testing Guidelines

### Writing Tests

1. **Test file location:** Mirror source structure in `tests/`
   ```
   imaginairy/api.py → tests/test_api.py
   imaginairy/samplers/kdiff.py → tests/samplers/test_kdiff.py
   ```

2. **Test naming:**
   ```python
   def test_function_name_behavior():
       """Test that function_name does expected behavior."""
   ```

3. **Use fixtures:** Define reusable test data in `conftest.py`

4. **Parameterized tests:** Test multiple scenarios
   ```python
   @pytest.mark.parametrize("sampler", ["ddim", "plms", "k_euler"])
   def test_sampler(sampler):
       ...
   ```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_api.py

# Run specific test
pytest tests/test_api.py::test_imagine

# Run with coverage
pytest --cov=imaginairy --cov-report=html

# Run fast tests only (skip slow GPU tests)
pytest -m "not slow"
```

### Test Coverage

- Aim for 80%+ coverage on new code
- Critical modules should have 90%+ coverage
- Add tests for bug fixes to prevent regression

### GPU Tests

Some tests require CUDA and are automatically skipped on CPU:

```python
@pytest.mark.skipif(get_device() != "cuda", reason="Requires CUDA")
def test_gpu_feature():
    ...
```

## Submitting Changes

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions/changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Build/tooling changes

**Examples:**

```
feat(controlnet): add support for depth-based control

fix(safety): handle edge case in NSFW detection

docs(readme): add troubleshooting section

test(samplers): add tests for k_euler sampler
```

### Pull Request Process

1. **Update documentation** if you changed functionality
2. **Add tests** for new features or bug fixes
3. **Update CHANGELOG** in README.md if appropriate
4. **Ensure CI passes:**
   - All tests pass
   - Linting passes
   - Code is formatted

5. **PR Description should include:**
   - What changes were made and why
   - How to test the changes
   - Screenshots (for visual changes)
   - Breaking changes (if any)
   - Related issues (closes #123)

### Code Review

- Be patient - maintainers review PRs as time allows
- Address feedback constructively
- Keep PRs focused - one feature/fix per PR
- Avoid force-pushing after review starts

## Project Structure

```
imaginAIry/
├── imaginairy/           # Main package
│   ├── api.py           # Public API
│   ├── schema.py        # Data models
│   ├── model_manager.py # Model loading
│   ├── cli/             # CLI commands
│   ├── samplers/        # Sampling algorithms
│   ├── modules/         # Core diffusion modules
│   ├── enhancers/       # Image enhancement
│   ├── img_processors/  # Image preprocessing
│   ├── vendored/        # Third-party code
│   └── configs/         # Model configurations
├── tests/               # Test suite
├── docs/                # Documentation
├── assets/              # Example images
└── scripts/             # Utility scripts
```

## Development Workflow

### Adding a New Feature

1. **Discuss first:** Open an issue to discuss the feature
2. **Design:** Plan the implementation
3. **Implement:** Write code following standards
4. **Test:** Add comprehensive tests
5. **Document:** Update docs and docstrings
6. **Submit:** Create PR with description

### Fixing a Bug

1. **Reproduce:** Create a test that fails
2. **Fix:** Implement the fix
3. **Verify:** Ensure test now passes
4. **Document:** Add to changelog if significant
5. **Submit:** Create PR with reference to issue

### Adding a New Sampler

1. Inherit from `ImageSampler` base class
2. Implement `sample()` method
3. Register in `samplers/__init__.py`
4. Add tests in `tests/samplers/`
5. Document in README.md

### Adding a New Model

1. Add `ModelConfig` entry in `config.py`
2. Add YAML config if needed
3. Test loading and generation
4. Document in README.md and `model-list` command

## Release Process

(For maintainers)

1. Update version in `setup.py`
2. Update CHANGELOG in README.md
3. Create git tag: `git tag v1.2.3`
4. Push tag: `git push --tags`
5. Run `make deploy` to publish to PyPI

## Getting Help

- **Questions:** Open a [Discussion](https://github.com/brycedrennan/imaginAIry/discussions)
- **Bugs:** Open an [Issue](https://github.com/brycedrennan/imaginAIry/issues)
- **Security:** See [SECURITY.md](SECURITY.md)

## Recognition

Contributors are recognized in:
- Git commit history
- Release notes for significant contributions
- README.md (for major features)

Thank you for contributing to ImaginAIry! 🎨🤖
