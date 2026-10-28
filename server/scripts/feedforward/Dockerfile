FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9
ENV TORCH_CUDA_ARCH_LIST=12.0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN python -m pip install --no-cache-dir 'numpy>=2,<2.3' 'setuptools<81' \
    https://github.com/facebookresearch/map-anything/archive/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9.tar.gz
WORKDIR /work
