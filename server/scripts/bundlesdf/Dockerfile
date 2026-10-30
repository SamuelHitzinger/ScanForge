# Bring-up candidate, NOT a validated working environment. See BRINGUP.md.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9
ENV DEBIAN_FRONTEND=noninteractive TORCH_CUDA_ARCH_LIST=12.0 FORCE_CUDA=1 MAX_JOBS=4 \
    CUDA_HOME=/usr/local/cuda PYOPENGL_PLATFORM=egl MPLBACKEND=Agg \
    PYTHONPATH=/opt/BundleSDF:/opt/BundleSDF/BundleTrack/build:/opt/BundleSDF/mycuda
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential cmake ninja-build libopencv-dev libpcl-dev libeigen3-dev \
    libyaml-cpp-dev libboost-all-dev libblas-dev liblapack-dev libgl1-mesa-dev \
    freeglut3-dev libzmq3-dev pybind11-dev libegl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir 'numpy==1.26.4' 'setuptools<81' wheel ninja \
    opencv-python-headless==4.11.0.86 scipy scikit-learn scikit-image trimesh open3d \
    'ruamel.yaml<0.19' transformations imageio matplotlib tqdm einops yacs kornia==0.7.4 \
    pymongo pyrender sacred wandb rtree xatlas dearpygui pyzmq gdown pybind11
WORKDIR /opt
RUN git clone https://github.com/NVlabs/BundleSDF.git && cd BundleSDF && \
    git checkout ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1
COPY patch_occ.py scanforge_occ.py /opt/scanforge-setup/
RUN python /opt/scanforge-setup/patch_occ.py /opt/BundleSDF
# Never use upstream build.sh: it resets TORCH_CUDA_ARCH_LIST and hardcodes Python 3.10.
RUN python -m pip install 'Cython==0.29.37'
RUN git clone --recursive https://github.com/NVIDIAGameWorks/kaolin.git /opt/kaolin && \
    cd /opt/kaolin && git checkout 06ffb7d955ca26b608c60a9e862327c56b226921 && git submodule update --init --recursive && \
    python -m pip install --no-build-isolation .
RUN git clone https://github.com/facebookresearch/pytorch3d.git /opt/pytorch3d && \
    cd /opt/pytorch3d && git checkout 33824be3cbc87a7dd1db0f6a9a9de9ac81b2d0ba && \
    python -m pip install --no-build-isolation .
RUN git clone https://github.com/NVlabs/nvdiffrast.git /opt/nvdiffrast && \
    cd /opt/nvdiffrast && git checkout 253ac4fcea7de5f396371124af597e6cc957bfae && \
    python -m pip install --no-build-isolation .
RUN cd /opt/BundleSDF/mycuda && python setup.py build_ext --inplace
RUN git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv.git /opt/opencv && \
    git -C /opt/opencv checkout 1d3b34ddd080bbf3e3d3cec58e11038fca21dcfe && \
    git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv_contrib.git /opt/opencv_contrib && \
    git -C /opt/opencv_contrib checkout 00c95d726ef09fa0242aa9f86ccc41bea31f2368 && \
    cmake -S /opt/opencv -B /opt/opencv/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DOPENCV_EXTRA_MODULES_PATH=/opt/opencv_contrib/modules -DWITH_CUDA=ON \
      -DCUDA_ARCH_BIN=12.0 -DCUDA_ARCH_PTX= -DWITH_CUDNN=OFF -DWITH_NVCUVID=OFF -DWITH_NVCUVENC=OFF \
      -DBUILD_LIST=core,imgproc,imgcodecs,features2d,calib3d,video,flann,cudev,cudaarithm,cudafeatures2d,cudaimgproc,cudaoptflow \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_python3=OFF \
      -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_OPENEXR=OFF && \
    cmake --build /opt/opencv/build -j4 && cmake --install /opt/opencv/build && ldconfig
# BundleTrack also includes highgui (even headless) and rgbd headers. Keep this
# incremental configure in its own layer so the completed CUDA build is reused.
RUN cmake -S /opt/opencv -B /opt/opencv/build \
      -DBUILD_LIST=core,imgproc,imgcodecs,features2d,calib3d,video,flann,cudev,cudaarithm,cudafeatures2d,cudaimgproc,cudaoptflow,highgui,rgbd && \
    cmake --build /opt/opencv/build -j4 && cmake --install /opt/opencv/build && ldconfig
RUN python -m pip install pybind11==2.13.6
COPY patch_build.py /opt/scanforge-setup/
RUN python /opt/scanforge-setup/patch_build.py /opt/BundleSDF
RUN sed -i -E 's/set\(CMAKE_CUDA_ARCHITECTURES "[^"]+"\)/set(CMAKE_CUDA_ARCHITECTURES "120")/g' /opt/BundleSDF/BundleTrack/CMakeLists.txt && \
    cmake -S /opt/BundleSDF/BundleTrack -B /opt/BundleSDF/BundleTrack/build -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DPython_EXECUTABLE=/opt/conda/bin/python -DPYTHON_EXECUTABLE=/opt/conda/bin/python \
      -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DOpenCV_DIR=/usr/local/lib/cmake/opencv4 && \
    cmake --build /opt/BundleSDF/BundleTrack/build -j4
# Official upstream readme's LoFTR checkpoint; downloaded only into the image.
RUN mkdir -p /opt/BundleSDF/BundleTrack/LoFTR/weights
RUN python -m gdown --folder https://drive.google.com/drive/folders/1xu2Pq6mZT5hmFgiYMBT9Zt8h1yO-3SIp -O /opt/loftr-weights && \
    find /opt/loftr-weights -name outdoor_ds.ckpt -exec cp '{}' /opt/BundleSDF/BundleTrack/LoFTR/weights/outdoor_ds.ckpt \; && \
    test -s /opt/BundleSDF/BundleTrack/LoFTR/weights/outdoor_ds.ckpt
RUN python -m pip install pandas==2.2.3
COPY patch_continual.py /opt/scanforge-setup/
RUN python /opt/scanforge-setup/patch_continual.py /opt/BundleSDF
WORKDIR /opt/BundleSDF
# BundleSDF route (docs/BUNDLESDF-ROUTE.md): upstream FAIL semantics, texture, free space,
# training-image/ray settings and Trimesh 5 compatibility. Last layer: compiled layers stay cached.
COPY patch_route.py scanforge_route.py /opt/scanforge-setup/
RUN python /opt/scanforge-setup/patch_route.py /opt/BundleSDF
