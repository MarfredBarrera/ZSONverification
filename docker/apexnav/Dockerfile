FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=all \
    EGL_PLATFORM=surfaceless

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg2 locales tzdata \
 && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git wget unzip zip pkg-config \
        libeigen3-dev libpcl-dev libarmadillo-dev \
        libjpeg-dev libglm-dev libegl1-mesa-dev libgl1-mesa-dev \
        xorg-dev freeglut3-dev libhdf5-dev libbullet-dev \
        python3-venv python3-dev python3-pip \
        tmux vim less htop iproute2 iputils-ping \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --recursive -b v0.6.3 https://github.com/osqp/osqp.git /tmp/osqp \
 && cmake -S /tmp/osqp -B /tmp/osqp/build -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /tmp/osqp/build -j"$(nproc)" \
 && cmake --install /tmp/osqp/build \
 && git clone -b v0.8.1 https://github.com/robotology/osqp-eigen.git /tmp/osqp-eigen \
 && cmake -S /tmp/osqp-eigen -B /tmp/osqp-eigen/build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /tmp/osqp-eigen/build -j"$(nproc)" \
 && cmake --install /tmp/osqp-eigen/build \
 && ldconfig \
 && rm -rf /tmp/osqp /tmp/osqp-eigen

ENV APEX_CORE_VENV=/opt/venv/apexnav
RUN python3 -m venv --system-site-packages ${APEX_CORE_VENV} \
 && ${APEX_CORE_VENV}/bin/pip install --no-cache-dir --upgrade pip setuptools wheel

ARG TORCH_VERSION=2.8.0
ARG TORCHVISION_VERSION=0.23.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
RUN ${APEX_CORE_VENV}/bin/pip install --no-cache-dir \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX}

COPY requirements-core.txt /tmp/requirements-core.txt
RUN ${APEX_CORE_VENV}/bin/pip install --no-cache-dir -r /tmp/requirements-core.txt

ARG SAM3_COMMIT=96914d2
RUN git clone https://github.com/facebookresearch/sam3.git /opt/sam3 \
 && cd /opt/sam3 \
 && git checkout --detach ${SAM3_COMMIT} \
 && ${APEX_CORE_VENV}/bin/pip install --no-cache-dir --no-deps . \
 && rm -rf /opt/sam3/.git

ARG HABITAT_SIM_TAG=v0.3.4
RUN git clone --branch ${HABITAT_SIM_TAG} --depth 1 --recursive \
        https://github.com/facebookresearch/habitat-sim.git /opt/habitat-sim \
 && cd /opt/habitat-sim \
 && HABITAT_BUILD_GUI_VIEWERS=OFF \
    ${APEX_CORE_VENV}/bin/pip install --no-cache-dir --no-build-isolation --no-deps . \
 && rm -rf /opt/habitat-sim/build /opt/habitat-sim/.git

ARG HABITAT_LAB_TAG=v0.3.4
RUN git clone --branch ${HABITAT_LAB_TAG} --depth 1 \
        https://github.com/facebookresearch/habitat-lab.git /opt/habitat-lab \
 && ${APEX_CORE_VENV}/bin/pip install --no-cache-dir -e /opt/habitat-lab/habitat-lab \
 && ${APEX_CORE_VENV}/bin/pip install --no-cache-dir -e /opt/habitat-lab/habitat-baselines

ENV CONDA_DIR=/opt/conda \
    APEX_VLM_ENV=/opt/conda/envs/apexnav_vlm
RUN curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" \
        -o /tmp/miniforge.sh \
 && bash /tmp/miniforge.sh -b -p ${CONDA_DIR} \
 && rm /tmp/miniforge.sh \
 && ${CONDA_DIR}/bin/conda create -y -n apexnav_vlm python=3.9 \
 && ${CONDA_DIR}/bin/conda clean -afy

RUN ${APEX_VLM_ENV}/bin/pip install --no-cache-dir \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX}

COPY requirements-vlm.txt /tmp/requirements-vlm.txt
RUN ${APEX_VLM_ENV}/bin/pip install --no-cache-dir -r /tmp/requirements-vlm.txt

RUN ${APEX_VLM_ENV}/bin/pip install --no-cache-dir --no-deps salesforce-lavis==1.0.2

RUN git clone --depth 1 https://github.com/IDEA-Research/GroundingDINO.git \
        /opt/external/GroundingDINO \
 && git clone --depth 1 https://github.com/WongKinYiu/yolov7.git \
        /opt/external/yolov7

RUN sed -i 's/torch\.load(w, map_location=map_location)/torch.load(w, map_location=map_location, weights_only=False)/' \
        /opt/external/yolov7/models/experimental.py \
 && grep -q "weights_only=False" /opt/external/yolov7/models/experimental.py

RUN find /opt/external/GroundingDINO/groundingdino/models/GroundingDINO/csrc \
        -type f \( -name '*.cu' -o -name '*.cpp' -o -name '*.h' \) -print0 \
    | xargs -0 sed -i \
        -e 's/\([A-Za-z_][A-Za-z0-9_]*\)\.type()\.is_cuda()/\1.is_cuda()/g' \
        -e 's/\([A-Za-z_][A-Za-z0-9_]*\)\.type()/\1.scalar_type()/g'

RUN cd /opt/external/GroundingDINO \
 && CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9" \
    ${APEX_VLM_ENV}/bin/pip install --no-cache-dir --no-build-isolation -e .

RUN echo "/opt/external/GroundingDINO" \
        > ${APEX_CORE_VENV}/lib/python3.12/site-packages/groundingdino_src.pth

ENV HF_HOME=/workspace/ApexNav/data/huggingface

ARG UID=1000
ARG GID=1000
RUN (getent group ${GID} || groupadd -g ${GID} apex) \
 && useradd -m -u ${UID} -g ${GID} -s /bin/bash apex \
 && mkdir -p /workspace/ApexNav

COPY apexnav-env.sh /opt/apexnav/apexnav-env.sh
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /opt/apexnav/apexnav-env.sh \
 && echo 'source /opt/apexnav/apexnav-env.sh' >> /root/.bashrc \
 && echo 'source /opt/apexnav/apexnav-env.sh' >> /home/apex/.bashrc

WORKDIR /workspace/ApexNav

ENV PYTHONPATH=/workspace/ApexNav:/workspace/ZSONverification

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
