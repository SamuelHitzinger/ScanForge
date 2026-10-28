FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9
ENV TORCH_CUDA_ARCH_LIST=12.0 CUDA_HOME=/usr/local/cuda MAX_JOBS=4 FORCE_CUDA=1 PYTHONPATH=/opt/2dgs
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir 'numpy<2' 'setuptools<81' ninja plyfile scipy trimesh open3d opencv-python-headless tqdm imageio matplotlib
COPY fetch_sources.py /opt/fetch_sources.py
RUN python /opt/fetch_sources.py
RUN sed -i '1i #include <cfloat>' /opt/2dgs/submodules/simple-knn/simple_knn.cu
RUN python -m pip install --no-build-isolation /opt/2dgs/submodules/diff-surfel-rasterization /opt/2dgs/submodules/simple-knn
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libusb-1.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir mediapy
# Open3D 0.20 double-scales already-metric float depths during TSDF activation:
# https://github.com/isl-org/Open3D/issues/7592 ; reproduced by tsdf_probe.py here.
RUN python -m pip install --no-cache-dir open3d==0.19.0
WORKDIR /opt/2dgs
