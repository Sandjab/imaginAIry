# ImaginAIry Architecture Documentation

## Overview

ImaginAIry is a production-ready Python library for AI image generation built on Stable Diffusion. This document describes the system architecture, design patterns, and key components.

**Version:** 12.0.3
**Last Updated:** 2025-11-22

## Table of Contents

1. [High-Level Architecture](#high-level-architecture)
2. [Core Components](#core-components)
3. [Data Flow](#data-flow)
4. [Design Patterns](#design-patterns)
5. [Module Descriptions](#module-descriptions)
6. [Extension Points](#extension-points)
7. [Performance Considerations](#performance-considerations)

---

## High-Level Architecture

### System Layers

```
┌──────────────────────────────────────────────────────────┐
│                    User Interface Layer                   │
│  ┌────────────────┐              ┌──────────────────────┐ │
│  │  CLI (Click)   │              │  Python API          │ │
│  │  imaginairy/   │              │  imagine(),          │ │
│  │  cli/          │              │  imagine_image_files │ │
│  └────────────────┘              └──────────────────────┘ │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│                   Application Layer                       │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  Core API (api.py)                                  │ │
│  │  - Orchestration                                    │ │
│  │  - Validation                                       │ │
│  │  - Safety filtering                                 │ │
│  └─────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  Schema Layer (schema.py)                           │ │
│  │  - ImaginePrompt (input)                            │ │
│  │  - ImagineResult (output)                           │ │
│  │  - Data validation                                  │ │
│  └─────────────────────────────────────────────────────┘ │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│                   Model Management Layer                  │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  MemoryAwareModel (model_manager.py)                │ │
│  │  - Lazy loading                                     │ │
│  │  - Model caching                                    │ │
│  │  - Memory optimization                              │ │
│  └─────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  Configuration (config.py)                          │ │
│  │  - Model definitions                                │ │
│  │  - ControlNet configs                               │ │
│  │  - Default parameters                               │ │
│  └─────────────────────────────────────────────────────┘ │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│                   Generation Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐ │
│  │  Samplers    │  │  Diffusion   │  │  ControlNet    │ │
│  │  DDIM, PLMS  │  │  UNet, VAE   │  │  Preprocessors │ │
│  │  K-Diffusion │  │  CLIP        │  │  Control modes │ │
│  └──────────────┘  └──────────────┘  └────────────────┘ │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│                   Enhancement Layer                       │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐ │
│  │  Upscaling   │  │  Face        │  │  Masking       │ │
│  │  RealESRGAN  │  │  CodeFormer  │  │  CLIPSeg       │ │
│  └──────────────┘  └──────────────┘  └────────────────┘ │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐ │
│  │  Safety      │  │  Captioning  │  │  Prompts       │ │
│  │  Filter      │  │  BLIP        │  │  Expansion     │ │
│  └──────────────┘  └──────────────┘  └────────────────┘ │
└───────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technologies |
|-------|-------------|
| **Framework** | PyTorch 1.13+, PyTorch Lightning |
| **Models** | Stable Diffusion, CLIP, BLIP, CodeFormer |
| **Inference** | Diffusers, Transformers |
| **CLI** | Click, Click-Shell |
| **Config** | OmegaConf (YAML) |
| **Image** | Pillow, OpenCV, Kornia |
| **Optimization** | xformers (CUDA only) |

---

## Core Components

### 1. Image Generation Pipeline

**Entry Point:** `imaginairy.api.imagine()`

```python
def imagine(
    prompts: List[ImaginePrompt],
    precision: str = "autocast",
    debug_img_callback: Optional[Callable] = None,
    add_caption: bool = False,
) -> Generator[ImagineResult, None, None]:
    """Core generation function - yields results as they're generated."""
```

**Pipeline Flow:**

```
Input Prompts
    ↓
Validation & Expansion
    ↓
Model Loading (MemoryAwareModel)
    ↓
Get Conditioning
    ├─ Text → CLIP Embeddings
    ├─ Negative Prompt → CLIP Embeddings
    └─ Control Image → Preprocessed Features (optional)
    ↓
Create Initial Latents
    ├─ Random Noise (text-to-image)
    └─ Encoded Image + Noise (image-to-image)
    ↓
Sampling Loop (20-50 iterations)
    ├─ Noise Prediction (UNet)
    ├─ Denoising Step (Sampler Algorithm)
    ├─ Classifier-Free Guidance
    └─ Mask Blending (inpainting)
    ↓
Decode Latents (VAE Decoder)
    ↓
Post-Processing
    ├─ Mask Reconstruction
    ├─ Face Enhancement (CodeFormer)
    ├─ Upscaling (RealESRGAN)
    └─ Safety Filtering
    ↓
ImagineResult
```

### 2. Model Management

**File:** `imaginairy/model_manager.py`

```python
class MemoryAwareModel:
    """
    Lazy-loading wrapper for Stable Diffusion models.

    Features:
    - Loads model only when first accessed
    - Caches loaded models globally
    - Automatically unloads unused models
    - Manages CUDA/MPS/CPU placement
    """
```

**Model Components:**

```
LatentDiffusion (DDPM)
    ├── model (UNet)
    │   └── Denoises latent images
    ├── first_stage_model (VAE)
    │   ├── encoder: Image → Latents
    │   └── decoder: Latents → Image
    └── cond_stage_model (CLIP)
        └── Text → Embeddings
```

**Loading Process:**

1. Check global `LOADED_MODELS` cache
2. If cached: return existing model
3. If not: load from config + weights
4. Instantiate from YAML config
5. Load state_dict from checkpoint
6. Move to appropriate device
7. Set to eval mode
8. Cache for reuse

### 3. Sampling Algorithms

**Base Class:** `imaginairy/samplers/base.py`

All samplers inherit from `ImageSampler` and implement:

```python
class ImageSampler(ABC):
    @abstractmethod
    def sample(
        self,
        num_steps: int,
        shape: Tuple[int, ...],
        conditioning: Dict[str, torch.Tensor],
        guidance_scale: float,
        ...
    ) -> torch.Tensor:
        """Denoise latent image over num_steps iterations."""
```

**Available Samplers:**

| Sampler | Type | Speed | Quality | Steps |
|---------|------|-------|---------|-------|
| DDIM | Deterministic | Medium | Good | 40 |
| PLMS | Deterministic | Medium | Good | 40 |
| k_dpmpp_2m | Stochastic | Fast | Excellent | 20 |
| k_euler | ODE Solver | Medium | Good | 30 |
| k_euler_a | Ancestral | Medium | Variable | 30 |
| k_heun | 2nd Order | Slow | Excellent | 30 |
| k_dpm_fast | Fast | Very Fast | Good | 20 |
| k_dpm_adaptive | Adaptive | Variable | Excellent | Auto |

**Sampler Selection:**

```python
# In samplers/__init__.py
SAMPLER_LOOKUP = {
    "ddim": DDIMSampler,
    "plms": PLMSSampler,
    "k_dpmpp_2m": DPMPPSampler,
    # ...
}

def get_sampler(name: str) -> ImageSampler:
    return SAMPLER_LOOKUP[name]()
```

### 4. ControlNet Integration

**File:** `imaginairy/img_processors/control_modes.py`

ControlNet allows guided image generation using structural information:

**Control Modes:**

| Mode | Input | Preprocessor | Use Case |
|------|-------|--------------|----------|
| canny | Image | Canny edge | Preserve edges |
| depth | Image | MiDaS depth | 3D structure |
| normal | Image | BAE normal map | Surface normals |
| hed | Image | HED boundaries | Soft edges |
| openpose | Image | Pose detection | Human poses |
| shuffle | Image | Content shuffle | Style transfer |
| edit | Image | Identity | InstructPix2Pix |

**Processing Flow:**

```
Input Image
    ↓
Preprocess (extract control signal)
    ├─ Canny: Edge detection
    ├─ Depth: MiDaS depth estimation
    ├─ Pose: OpenPose skeleton
    └─ Normal: BAE normal map
    ↓
Control Signal (processed image)
    ↓
ControlNet conditioning
    ↓
Merged with UNet during denoising
```

### 5. Enhancement Pipeline

**Face Enhancement:** `imaginairy/enhancers/face_restoration_codeformer.py`

```python
def enhance_faces(img: PIL.Image, fidelity: float = 0.5) -> PIL.Image:
    """
    Restore/enhance faces using CodeFormer.

    Args:
        fidelity: 0.0 = maximum quality, 1.0 = preserve identity
    """
```

**Upscaling:** `imaginairy/enhancers/upscale_realesrgan.py`

```python
def upscale_image(img: PIL.Image, scale: int = 4) -> PIL.Image:
    """Upscale using RealESRGAN (4x by default)."""
```

**Prompt Expansion:** `imaginairy/enhancers/prompt_expansion.py`

```python
def expand_prompts(prompt_text: str, n: int = 1) -> List[str]:
    """
    Expand prompt placeholders:
    - {option1|option2} → random selection
    - {_category_} → random from phraselist
    """
```

### 6. Safety Filtering

**File:** `imaginairy/safety.py`

```python
class EnhancedStableDiffusionSafetyChecker:
    """
    CLIP-based NSFW detection with adjustable thresholds.

    Modes:
    - STRICT: Filters all potentially inappropriate content
    - RELAXED: Only filters extreme content
    """

    def forward(self, clip_input) -> List[SafetyResult]:
        """Returns safety scores for batch of images."""
```

**Safety Architecture:**

```
Generated Image
    ↓
Blur Detection (fast pre-check)
    ↓
CLIP Feature Extraction
    ↓
Cosine Distance to Unsafe Concepts
    ├─ Special Care Concepts (3 categories)
    └─ NSFW Concepts (17 categories)
    ↓
Score Adjustment
    ↓
Threshold Comparison
    ↓
Filter Decision
    ├─ Safe: Return unchanged
    └─ Unsafe: Overlay red tint + flag
```

---

## Data Flow

### Text-to-Image Generation

```
User Prompt: "a cat"
    ↓
ImaginePrompt(
    prompt="a cat",
    seed=42,
    width=512, height=512,
    steps=30,
    sampler="k_dpmpp_2m"
)
    ↓
Validation
    ↓
Prompt Expansion: "a cat" → "a cat" (no placeholders)
    ↓
Load Model: SD-1.5
    ├─ UNet (from cache or download)
    ├─ VAE (from cache or download)
    └─ CLIP (from cache or download)
    ↓
Get Conditioning
    ├─ Positive: CLIP("a cat") → [1, 77, 768] embedding
    └─ Negative: CLIP("ugly, blurry...") → [1, 77, 768] embedding
    ↓
Create Noise: randn([1, 4, 64, 64], seed=42)
    ↓
Sampling (30 steps)
    │ For each timestep t in [1000, 960, ..., 0]:
    │   Noise Prediction: UNet(latent, t, conditioning)
    │   CFG: noise = uncond + 7.5 * (cond - uncond)
    │   Denoising: latent = latent - noise * step_size
    ↓
Decode: VAE.decode(latent) → [1, 3, 512, 512] tensor
    ↓
Convert: Tensor → PIL.Image
    ↓
Safety Filter: Check NSFW score
    ↓
ImagineResult(
    img=<PIL.Image>,
    prompt=<ImaginePrompt>,
    is_nsfw=False,
    timings={...}
)
```

### Image-to-Image with ControlNet

```
Init Image + Control Image + Prompt
    ↓
Validation
    ↓
Preprocess Control Image
    ├─ Resize to target dimensions
    ├─ Extract control signal (e.g., Canny edges)
    └─ Normalize
    ↓
Load Model with ControlNet weights
    ↓
Encode Init Image
    ├─ Resize: fit_within(512, 512)
    ├─ VAE.encode(init_img) → init_latent
    └─ Add noise: init_latent + noise * strength
    ↓
Get Conditioning
    ├─ Text: CLIP(prompt)
    └─ Control: ControlNet(control_image)
    ↓
Sampling with ControlNet
    │ For each step:
    │   UNet(latent, t, text_cond, control_cond)
    ↓
Decode → Post-process → Return
```

---

## Design Patterns

### 1. Strategy Pattern (Samplers)

**Problem:** Multiple denoising algorithms with same interface

**Solution:**

```python
# Base strategy
class ImageSampler(ABC):
    @abstractmethod
    def sample(...) -> torch.Tensor:
        pass

# Concrete strategies
class DDIMSampler(ImageSampler):
    def sample(...):
        # DDIM algorithm
        pass

class PLMSSampler(ImageSampler):
    def sample(...):
        # PLMS algorithm
        pass

# Context
class DiffusionModel:
    def __init__(self, sampler: ImageSampler):
        self.sampler = sampler

    def generate(self):
        return self.sampler.sample(...)
```

### 2. Factory Pattern (Model Loading)

**Problem:** Complex model instantiation from configs

**Solution:**

```python
def load_model_from_config(config: OmegaConf, state_dict: dict) -> LatentDiffusion:
    """Factory method for model creation."""
    # Instantiate from config
    model = instantiate_from_config(config.model)

    # Load weights
    model.load_state_dict(state_dict)

    return model

# Usage
config = OmegaConf.load("sd-v1-5.yaml")
weights = torch.load("sd-v1-5.ckpt")
model = load_model_from_config(config, weights)
```

### 3. Lazy Initialization

**Problem:** Expensive model loading on import

**Solution:**

```python
class LazyLoadingImage:
    """Don't load image until first access."""

    def __init__(self, filepath=None, url=None):
        self.filepath = filepath
        self.url = url
        self._img = None

    @property
    def img(self) -> PIL.Image:
        if self._img is None:
            self._img = self._load()
        return self._img

class MemoryAwareModel:
    """Don't load model until first attribute access."""

    def __getattr__(self, name):
        if not self._loaded:
            self._load_model()
        return getattr(self._model, name)
```

### 4. Registry Pattern

**Problem:** Lookup samplers/models by name

**Solution:**

```python
# Registration
SAMPLER_LOOKUP = {
    sampler.short_name: sampler
    for sampler in SAMPLERS
}

# Lookup
def get_sampler(name: str) -> Type[ImageSampler]:
    return SAMPLER_LOOKUP[name]

# Usage
sampler_class = get_sampler("k_dpmpp_2m")
sampler = sampler_class(...)
```

### 5. Context Manager

**Problem:** Resource cleanup and timing

**Solution:**

```python
class ImageLoggingContext:
    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        logger.info(f"Completed in {self.elapsed:.2f}s")

# Usage
with ImageLoggingContext() as ctx:
    result = generate_image(prompt)
```

---

## Module Descriptions

### `imaginairy/api.py` (708 lines)

**Purpose:** Core API and orchestration

**Key Functions:**
- `imagine()` - Main generation function (generator)
- `imagine_image_files()` - Convenience function with file saving
- `_generate_single_image()` - Internal generation logic

**Responsibilities:**
- Prompt validation
- Model loading coordination
- Generation pipeline orchestration
- Safety filtering
- Result packaging

### `imaginairy/schema.py` (420 lines)

**Purpose:** Data models and validation

**Key Classes:**
- `ImaginePrompt` - Input specification
- `ImagineResult` - Output container
- `WeightedPrompt` - Prompt combination
- `LazyLoadingImage` - Deferred image loading

### `imaginairy/model_manager.py` (450+ lines)

**Purpose:** Model lifecycle management

**Key Classes:**
- `MemoryAwareModel` - Lazy loading wrapper
- `ModelConfig` - Model metadata

**Functions:**
- `get_diffusion_model()` - Main entry point
- `load_model_from_config()` - Instantiation
- `resolve_model_weights()` - Path resolution

### `imaginairy/samplers/` (11 implementations)

**Base:** `base.py` - `ImageSampler` ABC
**Implementations:**
- `ddim.py` - DDIM sampler
- `plms.py` - PLMS sampler
- `kdiff.py` - 9 K-diffusion variants

### `imaginairy/modules/diffusion/ddpm.py` (large)

**Purpose:** Core diffusion model implementation

**Key Class:** `LatentDiffusion`
- UNet integration
- VAE encoder/decoder
- CLIP conditioning
- Sampling coordination

### `imaginairy/cli/` (CLI commands)

**Structure:**
- `main.py` - Entry point, command group
- `imagine.py` - Image generation command
- `edit.py` - Image editing command
- `describe.py` - Image captioning
- `upscale.py` - Image upscaling
- `train.py` - Concept training

---

## Extension Points

### Adding a New Sampler

1. **Create sampler class:**

```python
# imaginairy/samplers/my_sampler.py
from .base import ImageSampler

class MySampler(ImageSampler):
    short_name = "my_sampler"

    def sample(self, num_steps, shape, conditioning, ...):
        # Implement denoising algorithm
        pass
```

2. **Register sampler:**

```python
# imaginairy/samplers/__init__.py
from .my_sampler import MySampler

SAMPLERS = [
    # ... existing samplers
    MySampler,
]
```

3. **Add tests:**

```python
# tests/samplers/test_my_sampler.py
def test_my_sampler():
    prompt = ImaginePrompt("test", sampler_type="my_sampler")
    result = next(imagine(prompt))
    assert result.img is not None
```

### Adding a New Model

1. **Add config:**

```python
# imaginairy/config.py
ModelConfig(
    description="My Custom Model",
    short_name="my-model",
    config_path="configs/my-model.yaml",
    weights_url="https://example.com/weights.safetensors",
    default_image_size=768,
),
```

2. **Create YAML config (if needed):**

```yaml
# imaginairy/configs/my-model.yaml
model:
  target: imaginairy.modules.diffusion.ddpm.LatentDiffusion
  params:
    # Model architecture
```

### Adding a New Enhancer

```python
# imaginairy/enhancers/my_enhancer.py
def my_enhancement(img: PIL.Image, **kwargs) -> PIL.Image:
    """Apply custom enhancement."""
    # Process image
    return enhanced_img

# Use in post-processing
result.img = my_enhancement(result.img)
```

---

## Performance Considerations

### Memory Management

**Lazy Loading:**
- Models loaded only when accessed
- Images loaded on-demand
- Unused models automatically unloaded

**Precision Modes:**
```python
# Memory usage (approximate)
"full":      ~12GB VRAM (full precision)
"autocast":  ~6GB VRAM (mixed precision)
"fp16":      ~4GB VRAM (half precision)
```

**Device Placement:**
```python
# Automatic selection
device = get_device()  # "cuda" > "mps" > "cpu"

# Manual override
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
```

### Optimization Techniques

1. **xformers:** Efficient attention (CUDA only)
2. **Sliced attention:** Reduces memory on MPS
3. **VAE tiling:** Enables larger images
4. **Model caching:** Reuse loaded models

### Throughput Optimization

**Batch Processing:**
```python
prompts = [ImaginePrompt(...) for _ in range(10)]
for result in imagine(prompts):
    # Process results as generated
    pass
```

**Parallel Generation:**
- Use multiple processes with different GPU devices
- Share model cache directory

---

## Appendix: File Structure

```
imaginairy/
├── __init__.py          # Package exports
├── api.py               # Core API (708 lines)
├── schema.py            # Data models (420 lines)
├── config.py            # Model configs (250+ lines)
├── model_manager.py     # Model loading (450+ lines)
├── paths.py             # Path utilities
├── utils.py             # General utilities
├── img_utils.py         # Image utilities
├── log_utils.py         # Logging setup
├── safety.py            # Content filtering
├── cli/                 # CLI commands
│   ├── main.py
│   ├── imagine.py
│   ├── edit.py
│   └── ...
├── samplers/            # Sampling algorithms
│   ├── base.py
│   ├── ddim.py
│   ├── plms.py
│   └── kdiff.py
├── modules/             # Core diffusion
│   ├── diffusion/
│   │   ├── ddpm.py
│   │   ├── model.py
│   │   └── ...
│   ├── attention.py
│   ├── autoencoder.py
│   └── ...
├── enhancers/           # Post-processing
│   ├── upscale_realesrgan.py
│   ├── face_restoration_codeformer.py
│   ├── prompt_expansion.py
│   └── ...
├── img_processors/      # Control modes
│   ├── control_modes.py
│   ├── openpose.py
│   └── ...
├── vendored/            # Third-party code
│   ├── clip/
│   ├── blip/
│   ├── k_diffusion/
│   └── ...
└── configs/             # YAML configs
    ├── stable-diffusion-v1.yaml
    └── ...
```

---

**End of Architecture Documentation**
