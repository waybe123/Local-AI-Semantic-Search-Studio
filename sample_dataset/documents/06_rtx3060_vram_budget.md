# VRAM Budgeting for NVIDIA RTX 3060 6 GB Laptop GPUs

On a 6 GB VRAM laptop GPU, running inference in fp16 precision cuts model memory roughly in half compared to fp32. A balanced batch size of 16 images keeps peak VRAM safely under 2 GB while achieving high embedding throughput.
