# ImaginAIry API Examples

Comprehensive examples for using ImaginAIry programmatically in Python.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Text-to-Image](#text-to-image)
3. [Image-to-Image](#image-to-image)
4. [Inpainting & Masking](#inpainting--masking)
5. [ControlNet](#controlnet)
6. [Advanced Features](#advanced-features)
7. [Batch Processing](#batch-processing)
8. [Error Handling](#error-handling)

---

## Basic Usage

### Minimal Example

```python
from imaginairy import imagine, ImaginePrompt

# Simple generation
prompt = ImaginePrompt("a beautiful sunset")
result = next(imagine(prompt))
result.img.save("sunset.jpg")
```

### With Parameters

```python
from imaginairy import imagine, ImaginePrompt

prompt = ImaginePrompt(
    prompt="a majestic mountain landscape",
    negative_prompt="ugly, blurry, low quality",
    width=768,
    height=512,
    steps=30,
    seed=42,
    sampler_type="k_dpmpp_2m",
    upscale=True,
)

result = next(imagine(prompt))
result.img.save("mountain.jpg")

# Access metadata
print(f"Generated in {result.timings['total_time']:.2f}s")
print(f"Seed used: {result.prompt.seed}")
print(f"Is NSFW: {result.is_nsfw}")
```

---

## Text-to-Image

### Simple Text-to-Image

```python
from imaginairy import imagine, ImaginePrompt

prompts = [
    "a photo of a cat",
    "a painting of a dog",
    "a sketch of a bird",
]

for prompt_text in prompts:
    prompt = ImaginePrompt(prompt_text, seed=1)
    result = next(imagine(prompt))
    filename = prompt_text.replace(" ", "_") + ".jpg"
    result.img.save(filename)
```

### With Weighted Prompts

```python
from imaginairy import imagine, ImaginePrompt, WeightedPrompt

# Blend multiple concepts
prompt = ImaginePrompt([
    WeightedPrompt("cat", weight=1),
    WeightedPrompt("dog", weight=1),
])

result = next(imagine(prompt))
result.img.save("cat_dog_hybrid.jpg")
```

### Using Different Models

```python
from imaginairy import imagine, ImaginePrompt

models = ["SD-1.5", "SD-2.1", "openjourney-v2"]

for model_name in models:
    prompt = ImaginePrompt(
        "a fantasy treehouse village",
        model=model_name,
        seed=42,  # Same seed for comparison
    )
    result = next(imagine(prompt))
    result.img.save(f"treehouse_{model_name}.jpg")
```

### Different Samplers

```python
from imaginairy import imagine, ImaginePrompt

samplers = [
    ("ddim", 40),
    ("k_dpmpp_2m", 20),
    ("k_euler_a", 30),
]

for sampler_name, steps in samplers:
    prompt = ImaginePrompt(
        "a serene lake",
        sampler_type=sampler_name,
        steps=steps,
        seed=42,
    )
    result = next(imagine(prompt))
    result.img.save(f"lake_{sampler_name}.jpg")
```

---

## Image-to-Image

### Basic Image-to-Image

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

# Load init image
init_img = LazyLoadingImage(filepath="input.jpg")

# Transform the image
prompt = ImaginePrompt(
    prompt="turn this into a watercolor painting",
    init_image=init_img,
    init_image_strength=0.5,  # 0.0 = ignore init, 1.0 = keep init
)

result = next(imagine(prompt))
result.img.save("watercolor.jpg")
```

### Image-to-Image with URL

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

# Load from URL
url = "https://example.com/photo.jpg"
init_img = LazyLoadingImage(url=url)

prompt = ImaginePrompt(
    prompt="make it anime style",
    init_image=init_img,
    init_image_strength=0.4,
)

result = next(imagine(prompt))
result.img.save("anime_version.jpg")
```

### Varying Strength

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="portrait.jpg")

strengths = [0.2, 0.4, 0.6, 0.8]

for strength in strengths:
    prompt = ImaginePrompt(
        prompt="turn into oil painting",
        init_image=init_img,
        init_image_strength=strength,
        seed=42,
    )
    result = next(imagine(prompt))
    result.img.save(f"painting_strength_{strength}.jpg")
```

---

## Inpainting & Masking

### Text-Based Masking

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="photo.jpg")

prompt = ImaginePrompt(
    prompt="a vase of flowers",
    init_image=init_img,
    mask_prompt="table",  # Mask the table area
    mask_mode="replace",  # Replace masked area
    init_image_strength=0.1,
)

result = next(imagine(prompt))
result.img.save("flowers_on_table.jpg")
```

### Boolean Mask Logic

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="portrait.jpg")

# Complex mask: face but not hair or clothes
prompt = ImaginePrompt(
    prompt="a cyborg face",
    init_image=init_img,
    mask_prompt="face AND NOT (hair OR clothes){+5}",  # Expand mask by 5px
    mask_mode="replace",
    init_image_strength=0.2,
)

result = next(imagine(prompt))
result.img.save("cyborg_face.jpg")
```

### Mask Operators

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="bowl.jpg")

# Mask modifiers:
# {+n} - expand by n pixels
# {-n} - shrink by n pixels
# {*n} - multiply strength (select weaker matches)
# {/n} - divide strength (select stronger matches only)

prompt = ImaginePrompt(
    prompt="gold coins",
    init_image=init_img,
    mask_prompt="fruit OR stem{*6}",  # Amplify stem detection
    mask_mode="replace",
    mask_modify_original=True,  # Blend with original
)

result = next(imagine(prompt))
result.img.save("gold_coins.jpg")
```

### Mask Modes

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="photo.jpg")

# Mode: "keep" - keep masked area, generate rest
prompt_keep = ImaginePrompt(
    prompt="fantasy landscape",
    init_image=init_img,
    mask_prompt="person",
    mask_mode="keep",
)

# Mode: "replace" - replace masked area
prompt_replace = ImaginePrompt(
    prompt="robot",
    init_image=init_img,
    mask_prompt="person",
    mask_mode="replace",
)

result1 = next(imagine(prompt_keep))
result2 = next(imagine(prompt_replace))

result1.img.save("keep_person.jpg")
result2.img.save("replace_with_robot.jpg")
```

---

## ControlNet

### Canny Edge Control

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

control_img = LazyLoadingImage(filepath="reference.jpg")

prompt = ImaginePrompt(
    prompt="a photo of a woman with a hat",
    control_image=control_img,
    control_mode="canny",  # Edge detection
    control_strength=1.0,
)

result = next(imagine(prompt))
result.img.save("canny_guided.jpg")
```

### Depth Map Control

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

control_img = LazyLoadingImage(filepath="living_room.jpg")

prompt = ImaginePrompt(
    prompt="a modern minimalist living room",
    control_image=control_img,
    control_mode="depth",  # Preserve 3D structure
    control_strength=0.8,
)

result = next(imagine(prompt))
result.img.save("modern_room.jpg")
```

### OpenPose Control

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

# Extract pose from reference image
pose_img = LazyLoadingImage(filepath="person_pose.jpg")

prompt = ImaginePrompt(
    prompt="a superhero in action pose",
    control_image=pose_img,
    control_mode="openpose",  # Pose guidance
    control_strength=1.0,
)

result = next(imagine(prompt))
result.img.save("superhero.jpg")
```

### Normal Map Control

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

control_img = LazyLoadingImage(filepath="sculpture.jpg")

prompt = ImaginePrompt(
    prompt="a marble sculpture",
    control_image=control_img,
    control_mode="normal",  # Surface normals
)

result = next(imagine(prompt))
result.img.save("marble.jpg")
```

### HED Boundary Control

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

control_img = LazyLoadingImage(filepath="photo.jpg")

prompt = ImaginePrompt(
    prompt="a pencil sketch",
    control_image=control_img,
    control_mode="hed",  # Soft edges
    control_strength=0.9,
)

result = next(imagine(prompt))
result.img.save("sketch.jpg")
```

### Shuffle Control (Style Transfer)

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

style_img = LazyLoadingImage(filepath="painting.jpg")

prompt = ImaginePrompt(
    prompt="a landscape",
    control_image=style_img,
    control_mode="shuffle",  # Style transfer
)

result = next(imagine(prompt))
result.img.save("styled_landscape.jpg")
```

---

## Advanced Features

### Tiling

```python
from imaginairy import imagine, ImaginePrompt

# Generate tileable texture
prompt = ImaginePrompt(
    prompt="seamless wood texture",
    tile_mode=True,
)

result = next(imagine(prompt))
result.img.save("tileable_wood.jpg")
```

### 360° Panorama

```python
from imaginairy import imagine, ImaginePrompt

# Tile horizontally for 360° image
prompt = ImaginePrompt(
    prompt="360 degree equirectangular panorama of a beach sunset",
    tile_mode="x",  # Tile only on X axis
    width=1024,
    height=512,
    upscale=True,
)

result = next(imagine(prompt))
result.img.save("panorama_360.jpg")
```

### Outpainting

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage

init_img = LazyLoadingImage(filepath="portrait.jpg")

# Extend image in all directions
prompt = ImaginePrompt(
    prompt="person standing in a field",
    init_image=init_img,
    init_image_strength=0,
    outpaint="all200",  # Extend 200px in all directions
)

# Or specific directions
prompt2 = ImaginePrompt(
    prompt="person standing in a field",
    init_image=init_img,
    init_image_strength=0,
    outpaint="up100,down200,left50,right50",
)

result = next(imagine(prompt))
result.img.save("outpainted.jpg")
```

### Face Enhancement

```python
from imaginairy import imagine, ImaginePrompt

prompt = ImaginePrompt(
    prompt="portrait of a person",
    fix_faces=True,  # Apply CodeFormer face restoration
    fix_faces_fidelity=0.5,  # 0.0 = quality, 1.0 = identity
)

result = next(imagine(prompt))
result.img.save("portrait_enhanced.jpg")
```

### Upscaling

```python
from imaginairy import imagine, ImaginePrompt
from imaginairy.enhancers.upscale_realesrgan import upscale_image

# Option 1: Automatic upscaling
prompt = ImaginePrompt(
    prompt="detailed landscape",
    upscale=True,  # 4x upscale with RealESRGAN
)

result = next(imagine(prompt))
result.img.save("landscape_4x.jpg")

# Option 2: Manual upscaling
result = next(imagine(ImaginePrompt("landscape")))
upscaled = upscale_image(result.img)
upscaled.save("landscape_manual_4x.jpg")
```

### Progress Callback

```python
from imaginairy import imagine, ImaginePrompt

def progress_callback(img, description, img_count, step_count, prompt):
    """Called for each generation step."""
    print(f"Step {step_count}: {description}")
    # Optionally save intermediate images
    if step_count % 10 == 0:
        img.save(f"progress_{step_count}.jpg")

prompt = ImaginePrompt("a landscape", steps=50)

result = next(imagine(
    prompt,
    debug_img_callback=progress_callback
))

result.img.save("final.jpg")
```

### Caption Text

```python
from imaginairy import imagine_image_files, ImaginePrompt

prompts = [
    ImaginePrompt("a cat"),
    ImaginePrompt("a dog"),
]

# Save with caption text on images
imagine_image_files(
    prompts,
    outdir="./outputs",
    print_caption=True,  # Adds text overlay
)
```

---

## Batch Processing

### Multiple Prompts

```python
from imaginairy import imagine, ImaginePrompt

prompts = [
    ImaginePrompt("a cat", seed=i)
    for i in range(10)
]

# Generator yields results as they're ready
for i, result in enumerate(imagine(prompts)):
    result.img.save(f"cat_{i:02d}.jpg")
    print(f"Generated {i+1}/10")
```

### Parallel Processing

```python
from imaginairy import imagine, ImaginePrompt
from multiprocessing import Pool
import os

def generate_image(args):
    """Worker function for parallel generation."""
    prompt_text, seed, gpu_id = args

    # Assign GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    prompt = ImaginePrompt(prompt_text, seed=seed)
    result = next(imagine(prompt))
    filename = f"{prompt_text}_{seed}.jpg"
    result.img.save(filename)
    return filename

# Distribute across 4 GPUs
tasks = [
    ("landscape", i, i % 4)
    for i in range(100)
]

with Pool(processes=4) as pool:
    results = pool.map(generate_image, tasks)

print(f"Generated {len(results)} images")
```

### Variations with Same Seed

```python
from imaginairy import imagine, ImaginePrompt

base_prompt = "a beautiful flower"
seed = 42

variations = [
    base_prompt,
    base_prompt + ", watercolor style",
    base_prompt + ", oil painting",
    base_prompt + ", pencil sketch",
]

for i, prompt_text in enumerate(variations):
    prompt = ImaginePrompt(prompt_text, seed=seed)
    result = next(imagine(prompt))
    result.img.save(f"flower_variation_{i}.jpg")
```

---

## Error Handling

### Basic Error Handling

```python
from imaginairy import imagine, ImaginePrompt
from imaginairy.schema import ImaginePrompt

try:
    prompt = ImaginePrompt(
        prompt="test",
        width=513,  # Not multiple of 8
    )
    result = next(imagine(prompt))

except ValueError as e:
    print(f"Invalid parameters: {e}")

except RuntimeError as e:
    print(f"Generation failed: {e}")
```

### Retry Logic

```python
from imaginairy import imagine, ImaginePrompt
import time

def generate_with_retry(prompt, max_retries=3):
    """Generate with automatic retry on failure."""

    for attempt in range(max_retries):
        try:
            result = next(imagine(prompt))
            return result

        except RuntimeError as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"Attempt {attempt+1} failed: {e}")
                print(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

    return None

prompt = ImaginePrompt("a landscape")
result = generate_with_retry(prompt)
```

### Handling NSFW Content

```python
from imaginairy import imagine, ImaginePrompt

prompt = ImaginePrompt("a photo")

result = next(imagine(prompt))

if result.is_nsfw:
    print("Warning: Generated image was flagged as NSFW")
    print(f"NSFW score: {result.safety_score.nsfw_score}")
    # Handle accordingly (don't save, regenerate, etc.)
else:
    result.img.save("safe_image.jpg")
```

### Resource Management

```python
from imaginairy import imagine, ImaginePrompt
import torch

def generate_with_cleanup(prompt):
    """Generate and ensure GPU memory is freed."""

    try:
        result = next(imagine(prompt))
        return result

    finally:
        # Force GPU memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

prompt = ImaginePrompt("a landscape")
result = generate_with_cleanup(prompt)
```

---

## Utility Functions

### Image Captioning

```python
from imaginairy.enhancers.describe_image_blip import generate_caption
from PIL import Image

img = Image.open("photo.jpg")
caption = generate_caption(img)
print(f"Caption: {caption}")
```

### Prompt Expansion

```python
from imaginairy.enhancers.prompt_expansion import expand_prompts

# Expand placeholders
template = "a {red|blue|green} {cat|dog}"

expanded = expand_prompts(
    prompt_text=template,
    n=4,  # Generate 4 variations
)

print(expanded)
# ['a red cat', 'a blue dog', 'a green cat', 'a red dog']
```

### Check Available Models

```python
from imaginairy.config import MODEL_CONFIGS

for config in MODEL_CONFIGS:
    print(f"{config.short_name}: {config.description}")
```

---

## Complete Examples

### Complete Workflow

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage
from imaginairy.enhancers.upscale_realesrgan import upscale_image
import logging

# Enable logging
logging.basicConfig(level=logging.INFO)

# 1. Generate base image
print("Generating base image...")
prompt = ImaginePrompt(
    prompt="a serene mountain lake at sunset, professional photography",
    negative_prompt="ugly, blurry, low quality, amateur",
    width=768,
    height=512,
    steps=40,
    seed=42,
    sampler_type="k_dpmpp_2m",
)

result = next(imagine(prompt))

# 2. Save base image
result.img.save("lake_base.jpg")
print(f"Base image generated in {result.timings['total_time']:.2f}s")

# 3. Upscale
print("Upscaling...")
upscaled = upscale_image(result.img)
upscaled.save("lake_upscaled.jpg")

# 4. Create variation with different style
print("Creating variation...")
variation_prompt = ImaginePrompt(
    prompt="oil painting of mountain lake at sunset",
    init_image=LazyLoadingImage(filepath="lake_base.jpg"),
    init_image_strength=0.5,
    seed=42,
)

variation = next(imagine(variation_prompt))
variation.img.save("lake_painting.jpg")

print("Complete!")
```

### Batch Image Processing

```python
from imaginairy import imagine, ImaginePrompt, LazyLoadingImage
from pathlib import Path

# Process all images in a directory
input_dir = Path("input_photos")
output_dir = Path("stylized_photos")
output_dir.mkdir(exist_ok=True)

style_prompt = "turn this into a watercolor painting"

for img_path in input_dir.glob("*.jpg"):
    print(f"Processing {img_path.name}...")

    prompt = ImaginePrompt(
        prompt=style_prompt,
        init_image=LazyLoadingImage(filepath=str(img_path)),
        init_image_strength=0.5,
    )

    result = next(imagine(prompt))

    output_path = output_dir / img_path.name
    result.img.save(output_path)

    print(f"Saved to {output_path}")
```

---

## Best Practices

### 1. Memory Management

```python
# Clear GPU memory between large batches
import torch

for batch in large_dataset:
    results = imagine(batch)
    # Process results...

    # Clear cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

### 2. Reproducibility

```python
# Always set seed for reproducible results
prompt = ImaginePrompt(
    prompt="test",
    seed=42,  # Fixed seed
)
```

### 3. Quality Settings

```python
# High quality settings
prompt = ImaginePrompt(
    prompt="detailed portrait",
    steps=50,  # More steps = better quality
    sampler_type="k_dpmpp_2m",  # High-quality sampler
    upscale=True,  # 4x upscale
    fix_faces=True,  # Enhance faces
    negative_prompt="ugly, blurry, low quality, distorted",
)
```

### 4. Performance Optimization

```python
# Fast generation settings
prompt = ImaginePrompt(
    prompt="quick test",
    steps=20,  # Fewer steps
    sampler_type="k_dpm_fast",  # Fast sampler
    width=512,  # Smaller size
    height=512,
)
```

---

## Troubleshooting

### Out of Memory

```python
# Reduce image size
prompt = ImaginePrompt("test", width=512, height=512)

# Use CPU (slow but no memory limit)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Or specify precision
result = next(imagine(prompt, precision="fp16"))
```

### Slow Generation

```python
# Use faster sampler
prompt = ImaginePrompt(
    "test",
    sampler_type="k_dpm_fast",  # or "k_dpmpp_2m"
    steps=20,  # Reduce steps
)
```

### Poor Quality

```python
# Increase quality
prompt = ImaginePrompt(
    "detailed image",
    steps=50,  # More steps
    prompt_strength=8.0,  # Higher CFG scale
    negative_prompt="ugly, blurry, low quality, deformed, distorted",
)
```

---

For more examples, see the [test suite](../tests/) and [README.md](../README.md).
