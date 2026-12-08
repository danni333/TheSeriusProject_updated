# Installation Guide

Detailed installation instructions for Serius LLM Engine.

## Building from Source

### Prerequisites

- **C++20 compiler**: GCC 10+, Clang 12+, or MSVC 2022
- **CMake**: Version 3.25 or higher
- **Git**: For cloning the repository

### Optional Dependencies

- **CUDA**: 12.0+ for GPU acceleration (NVIDIA)

> **Note**: Vulkan, Metal, and ROCm backends are **not implemented**. GPU
> acceleration is CUDA-only (`SERIUS_USE_CUDA`).

### Build Steps

```bash
# Clone the repository
git clone https://github.com/danni333/TheSeriusProject_updated.git
cd TheSeriusProject_updated

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release -DSERIUS_USE_CUDA=ON  # CUDA if available

# Build
cmake --build . --config Release -j

# (Optional) Install
cmake --install .
```

### Windows (MSVC)

```powershell
# Clone the repository
git clone https://github.com/danni333/TheSeriusProject_updated.git
cd TheSeriusProject_updated

# Configure (Visual Studio generator)
cmake -B build -G "Visual Studio 17 2022" -A x64 -DSERIUS_USE_CUDA=ON

# Build
cmake --build build --config Release
```

The resulting binary is `build\src\serius.exe` (Release) or
`build\src\Debug\serius.exe`. For a lean CUDA-off build use
`-B build-lean` instead of `-B build`.

### Build Options

| Option | Description | Default |
|--------|-------------|---------|
| `SERIUS_USE_CUDA` | Enable CUDA support | OFF |
| `SERIUS_USE_NCCL` | Enable NCCL for distributed training | OFF |
| `SERIUS_USE_MPI` | Enable MPI for distributed training | OFF |

### Troubleshooting Build Errors

**CMake version too old:**
```bash
# Install newer CMake via package manager
# Ubuntu/Debian
sudo apt-get install cmake

# macOS
brew install cmake
```

**CUDA not found:**
```bash
# Set CUDA path manually
cmake .. -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.0
```

## Installing Pre-built Binaries

### Linux

```bash
wget https://github.com/danni333/TheSeriusProject_updated/releases/latest/download/serius-linux-x64.tar.gz
tar -xzf serius-linux-x64.tar.gz
export PATH=$PATH:$(pwd)/serius-linux-x64/bin
```

### macOS

```bash
curl -L https://github.com/danni333/TheSeriusProject_updated/releases/latest/download/serius-macos-x64.tar.gz -o serius.tar.gz
tar -xzf serius.tar.gz
export PATH=$PATH:$(pwd)/serius-macos-x64/bin
```

### Windows

Two supported paths:

**Portable ZIP + one-line installer.** The release ZIP
(`serius-windows-x64.zip`) contains `serius.exe`, the bundled VC++ runtime
DLLs, the `ui/` web interface and a `README.txt` quickstart. Install it
with:

```powershell
irm https://raw.githubusercontent.com/danni333/TheSeriusProject_updated/main/scripts/install.ps1 | iex
```

The script verifies the SHA-256 checksum, extracts into
`%USERPROFILE%\.serius\bin` and adds it to the user `PATH`.

**MSI installer.** `Serius-Setup-<version>-x64.msi` installs per-machine
into `Program Files\Serius` and registers the install dir in the system
`PATH`. Both artifacts are produced by `scripts/package.ps1` (see below).

> If no GitHub Release assets exist yet, build the packages locally —
> see "Building the Windows packages".

## GPU Setup

### NVIDIA (CUDA)

1. Install CUDA Toolkit 12.0+: https://developer.nvidia.com/cuda-downloads
2. Install cuDNN 8.9+: https://developer.nvidia.com/cudnn
3. Build with `SERIUS_USE_CUDA=ON`

### AMD (ROCm) / Apple Silicon (Metal)

Not supported — no ROCm or Metal backend is implemented. On non-NVIDIA
hardware the engine runs on CPU only.

## Verification

Test your installation:

```bash
# Check version
serius --version

# Run diagnostics (also checks a free port for `serius serve`)
serius doctor

# Try a simple generation (requires model)
serius chat -m ./models/model.gguf --max-tokens 10
```

## Building the Windows packages

`scripts/package.ps1` produces the distributables consumed by the
installer and MSI paths above:

```powershell
# From the repo root, after a Release build exists in build-lean\
.\scripts\package.ps1                 # ZIP only if WiX is missing
.\scripts\package.ps1 -SkipMsi        # force ZIP only
.\scripts\package.ps1 -WithCuda -BuildDir build_cuda   # + CUDA DLLs (~550 MB)
```

Outputs land in `dist/`:

- `serius-windows-x64.zip` (+ `.sha256`) — portable package used by
  `install.ps1`.
- `Serius-Setup-<version>-x64.msi` (+ `.sha256`) — WiX installer; built
  automatically when WiX is available (`wix` CLI on PATH, or WiX 3.14
  binaries — `candle.exe`/`light.exe` — in `~/tools/wix314` or
  `-WiXDir`).

Code signing is optional: pass `-SignThumbprint`/`-SignPfx` or set
`SERIUS_SIGN_THUMBPRINT`/`SERIUS_SIGN_PFX`/`SERIUS_SIGN_PASSWORD`
(see `scripts/sign.ps1`). Unsigned artifacts trigger SmartScreen on
first run — expected for local builds.

The Linux/macOS packaging path is `scripts/install.sh` (developer install)
plus the CI workflows in `.github/workflows/` that publish release
assets.

- [Quick Start Guide](getting-started.md)
- [CLI Reference](cli-reference.md)
- [Supported Models](supported-models.md)
