# Security Policy

## Supported Versions

We provide security updates for the following versions:

| Version | Supported          |
| ------- | ------------------ |
| 12.x.x  | :white_check_mark: |
| 11.x.x  | :white_check_mark: |
| < 11.0  | :x:                |

## Security Features

### Content Safety Filtering

ImaginAIry includes built-in content safety filtering to detect and filter potentially inappropriate generated images.

**Safety Modes:**

1. **STRICT (Default):**
   - Filters all NSFW content
   - Uses enhanced detection with special care categories
   - Recommended for all users

2. **RELAXED:**
   - Only filters extreme content
   - Use with caution and responsibility

**Configuration:**

```bash
# Environment variable (use with caution)
export IMAGINAIRY_SAFETY_MODE=strict  # or "relaxed"

# In code
from imaginairy import imagine, ImaginePrompt
# Safety filtering is automatic
```

**Important:** The safety filter is not perfect and may occasionally produce false positives or false negatives. Always review generated content.

## Security Considerations

### Model Loading

**Risk:** Loading untrusted model checkpoint files

ImaginAIry can load custom Stable Diffusion model weights. Be aware:

1. **Pickle Vulnerability:** Traditional `.ckpt` files use pickle serialization, which can execute arbitrary code
2. **Safetensors Recommended:** Use `.safetensors` format when possible (safer serialization)
3. **Trust Your Sources:** Only load models from trusted sources

**Best Practices:**

```bash
# ✅ Good: Using safetensors
imagine --model path/to/trusted-model.safetensors "prompt"

# ⚠️ Caution: Using pickle-based checkpoint
imagine --model path/to/model.ckpt "prompt"  # Only from trusted sources!
```

**Verification:**

If you must use `.ckpt` files:
- Download from official sources only
- Verify checksums when provided
- Use in isolated environments
- Consider converting to safetensors format

### File System Security

**Output Paths:**

ImaginAIry creates files in specified output directories. Be cautious with path specifications:

```bash
# ✅ Safe: Relative paths in project directory
imagine "prompt" --outdir ./outputs

# ⚠️ Check: Absolute paths
imagine "prompt" --outdir /safe/path/outputs

# ❌ Avoid: Paths outside your control
imagine "prompt" --outdir /etc/outputs  # Never do this!
```

**Input Paths:**

When loading init images or control images:
- Validate paths before use in scripts
- Be cautious with user-provided paths
- Use path canonicalization to prevent directory traversal

### Dependency Security

ImaginAIry depends on numerous third-party packages. We:

- Regularly update dependencies
- Monitor security advisories
- Pin versions to avoid unexpected changes

**Your Responsibility:**

```bash
# Check for known vulnerabilities
pip install safety
safety check

# Keep dependencies updated
pip install --upgrade imaginairy
```

### Remote Resources

**Image URLs:**

ImaginAIry can load images from URLs for init-image or control-image:

```python
from imaginairy import LazyLoadingImage
img = LazyLoadingImage(url="https://example.com/image.jpg")
```

**Security Considerations:**
- URLs are validated before fetching
- HTTPS is enforced for remote resources
- Timeouts prevent hanging on slow connections
- File size limits prevent memory exhaustion

**Best Practices:**
- Only use URLs from trusted sources
- Prefer local files when possible
- Validate content before processing

### Model Download Security

**Automatic Downloads:**

ImaginAIry automatically downloads model weights on first use:

- Downloaded from HuggingFace (trusted source)
- Cached in `~/.cache/huggingface/`
- ~4-10GB of disk space required

**Custom Cache Location:**

```bash
# Use isolated cache directory
export HUGGINGFACE_HUB_CACHE=/path/to/cache
export TORCH_HOME=/path/to/torch/cache
export CLIP_CACHE=/path/to/clip/cache
export IMAGINAIRY_CACHE=/path/to/imaginairy/cache
```

### Environment Variables

**Safety Mode:**

```bash
# Default: STRICT
IMAGINAIRY_SAFETY_MODE=strict

# Disable filtering (USE WITH EXTREME CAUTION)
IMAGINAIRY_SAFETY_MODE=relaxed
```

**Note:** The `IMAGINAIRY_SAFETY_MODE` variable is intentionally undocumented in user-facing docs. This creates a slight barrier to entry, as requested by the maintainer. Please use responsibly.

### Multi-User Environments

If running ImaginAIry in a multi-user environment:

1. **Isolate Model Cache:** Use per-user cache directories
2. **Output Permissions:** Set appropriate file permissions on generated images
3. **Content Filtering:** Enable STRICT safety mode
4. **Resource Limits:** Consider memory/GPU limits per user
5. **Logging:** Log generation requests for audit trail

### Privacy Considerations

**Prompt Privacy:**

- Prompts and generated images are stored locally
- Metadata (including prompts) is embedded in image EXIF data
- Consider privacy when sharing generated images

**Metadata Removal:**

```bash
# Remove EXIF metadata from generated images
exiftool -all= generated_image.jpg

# Or use ImageMagick
convert generated_image.jpg -strip cleaned_image.jpg
```

**Network Privacy:**

- Model downloads occur over HTTPS
- No telemetry or usage tracking
- No data sent to external services (except HuggingFace for model downloads)

## Known Security Limitations

### 1. Safety Filter Bypass

The content safety filter is not foolproof:
- Sophisticated prompts may bypass detection
- Filter can produce false positives/negatives
- Not a replacement for human review

### 2. Pickle Deserialization

`.ckpt` files use pickle, which can execute arbitrary code:
- **Mitigation:** Prefer safetensors format
- **Warning:** Only load models from trusted sources

### 3. Resource Exhaustion

Image generation is resource-intensive:
- Large images can consume 10GB+ GPU memory
- CPU generation is very slow (potential DoS)
- **Mitigation:** Set resource limits in production

### 4. Path Traversal

File operations could be vulnerable to path traversal:
- **Mitigation:** Validate and sanitize all file paths
- **Status:** Partial validation in place, more needed

## Reporting a Vulnerability

**Please DO NOT report security vulnerabilities through public GitHub issues.**

Instead, please email the maintainer:

- **Contact:** [Create a security advisory](https://github.com/brycedrennan/imaginAIry/security/advisories/new)
- **Response Time:** We aim to respond within 48 hours
- **Disclosure:** We follow coordinated disclosure practices

**Include in your report:**

1. **Description** of the vulnerability
2. **Steps to reproduce** the issue
3. **Potential impact** (what an attacker could do)
4. **Suggested fix** (if you have one)
5. **Your contact information** for follow-up

**What to expect:**

1. **Acknowledgment** within 48 hours
2. **Initial assessment** within 1 week
3. **Fix timeline** communicated
4. **Credit** in release notes (if desired)

## Security Best Practices for Users

### For Individual Users

1. **Keep Updated:**
   ```bash
   pip install --upgrade imaginairy
   ```

2. **Use Default Safety:**
   - Don't disable safety filtering unless necessary
   - Review generated content

3. **Trusted Models Only:**
   - Download models from official sources
   - Verify checksums when available
   - Prefer safetensors over pickle

4. **Secure Storage:**
   - Set appropriate permissions on output directories
   - Be mindful of EXIF metadata in shared images

### For Developers/Integrations

1. **Input Validation:**
   ```python
   # Validate user prompts
   if len(prompt) > 1000:
       raise ValueError("Prompt too long")

   # Sanitize file paths
   from pathlib import Path
   output_path = Path(user_output).resolve()
   if not output_path.is_relative_to(safe_dir):
       raise ValueError("Invalid output path")
   ```

2. **Resource Limits:**
   ```python
   # Limit image dimensions
   MAX_DIMENSION = 2048
   if width > MAX_DIMENSION or height > MAX_DIMENSION:
       raise ValueError(f"Dimensions exceed limit: {MAX_DIMENSION}")
   ```

3. **Rate Limiting:**
   - Implement rate limits for generation requests
   - Prevent resource exhaustion attacks

4. **Audit Logging:**
   - Log all generation requests
   - Monitor for suspicious patterns
   - Track resource usage

5. **Isolation:**
   - Run in containers with resource limits
   - Separate cache directories per user
   - Use separate Python environments

### For Production Deployments

1. **Container Security:**
   ```dockerfile
   # Run as non-root user
   USER imaginairy

   # Limit capabilities
   # --cap-drop=ALL --cap-add=CHOWN,SETUID,SETGID
   ```

2. **Network Security:**
   - No inbound network access needed (except web UI)
   - Outbound only for model downloads
   - Consider air-gapped setup with pre-downloaded models

3. **Monitoring:**
   - GPU/CPU usage
   - Memory consumption
   - Generation queue depth
   - Failed safety checks

4. **Content Moderation:**
   - Additional content filtering
   - Human review process
   - Automated flagging system

## Security Checklist

Before deploying ImaginAIry in production:

- [ ] Latest version installed
- [ ] Safety filtering enabled (STRICT mode)
- [ ] Only trusted model sources configured
- [ ] Output directory permissions set correctly
- [ ] Input validation implemented
- [ ] Resource limits configured
- [ ] Audit logging enabled
- [ ] Container security hardened (if using Docker)
- [ ] Rate limiting implemented
- [ ] Monitoring and alerting set up
- [ ] Incident response plan in place
- [ ] Regular security updates scheduled

## Additional Resources

- [OWASP Top 10](https://owasp.org/www-project-top-ten/)
- [Python Security Best Practices](https://python.readthedocs.io/en/stable/library/security_warnings.html)
- [PyTorch Security](https://pytorch.org/docs/stable/notes/security.html)
- [HuggingFace Security](https://huggingface.co/docs/hub/security)

## Acknowledgments

We thank security researchers who responsibly disclose vulnerabilities. Contributors will be acknowledged in release notes unless they prefer to remain anonymous.

---

**Last Updated:** 2025-11-22
**Version:** 1.0
