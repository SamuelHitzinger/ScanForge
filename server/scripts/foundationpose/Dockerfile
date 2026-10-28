# Isolated experimental layer. Requires the BundleSDF builder's sm_120 image.
ARG BASE_IMAGE=scanforge-bundlesdf:sm120
FROM ${BASE_IMAGE}
ENV TORCH_CUDA_ARCH_LIST=12.0 FORCE_CUDA=1 MAX_JOBS=4 \
    PYTHONPATH=/opt/FoundationPose:/opt/FoundationPose/mycpp/build \
    PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
WORKDIR /opt
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://codeload.github.com/NVlabs/FoundationPose/tar.gz/a1b694b83e633c2cb6115b9063d940a687759392','/tmp/foundationpose.tgz')" && \
    mkdir /opt/FoundationPose && tar xzf /tmp/foundationpose.tgz --strip-components=1 -C /opt/FoundationPose && rm /tmp/foundationpose.tgz && \
    echo a1b694b83e633c2cb6115b9063d940a687759392 > /opt/FoundationPose/SCANFORGE_COMMIT
RUN python -m pip install --no-cache-dir 'numpy<2' 'opencv-python-headless<4.12' warp-lang omegaconf meshcat webdataset pypng roma seaborn openpyxl imgaug timm albumentations pycocotools
RUN cmake -S /opt/FoundationPose/mycpp -B /opt/FoundationPose/mycpp/build \
      -DPYTHON_EXECUTABLE=/opt/conda/bin/python -DPython_EXECUTABLE=/opt/conda/bin/python \
      -Dpybind11_DIR=/opt/conda/lib/python3.11/site-packages/pybind11/share/cmake/pybind11 && \
    cmake --build /opt/FoundationPose/mycpp/build -j4
RUN python -m gdown --folder https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i -O /opt/FoundationPose/weights
WORKDIR /opt/FoundationPose
RUN python -m pip install --no-cache-dir h5py
