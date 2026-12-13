# Safe Model Loading Without Arbitrary Pickle Execution

Importing local model checkpoints enforces safetensors or ONNX weight formats and rejects arbitrary pickle binaries. Integrity verification computes SHA-256 digests across every model configuration and weight file.
