# Automatic CPU Fallback on Out-of-Memory Conditions

When CUDA VRAM is exhausted or no NVIDIA GPU is present, the runtime halves batch size iteratively and falls back cleanly to multi-threaded CPU execution in fp32 precision without crashing the indexing queue.
