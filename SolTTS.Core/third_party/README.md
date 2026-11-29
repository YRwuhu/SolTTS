# third_party

## `onnxruntime_ggml`

Plugin execution provider from [onnxruntime-ggml](https://github.com/thewh1teagle/onnxruntime-ggml) `v0.2.0`, used to run the V1 VITS vocoder on GPU (`UseVocoderGgml: true`; Vulkan on Windows/Linux, Metal on macOS). If the library is absent or cannot initialize, SolTTS falls back to CPU automatically.

### Installation

1. **Bundled directory (copied automatically at build time)**:
   Download the matching archive from the [v0.2.0 release](https://github.com/thewh1teagle/onnxruntime-ggml/releases/tag/v0.2.0) and place the library here:
   - Windows: `onnxruntime_ggml.dll`
   - Linux: `libonnxruntime_ggml.so`
   - macOS: `libonnxruntime_ggml.dylib`

2. **Runtime override via environment variable**:
   Point `SOLTTS_GGML_LIBRARY` to the library path without copying it into the build tree:

   ```bash
   # Windows (cmd)
   set SOLTTS_GGML_LIBRARY=C:\path\to\onnxruntime_ggml.dll

   # Linux / macOS
   export SOLTTS_GGML_LIBRARY=/path/to/libonnxruntime_ggml.so
   ```
