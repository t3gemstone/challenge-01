# TIDL derleme ortamı (ana makinede, x86_64). Kartın yazılımı: PSDK 11.00.00.06 (t3-gem-o1-edgeai 11.0)
# -> uyumlu derleyici: TI edgeai-tidl-tools 11_00_06_00, SOC AM67A (J722S).
# TI'ın setup.sh'ı yerine yalnızca ONNX derlemesi için gereken parçalar kurulur (~1 GB imaj).
FROM ubuntu:22.04

ARG REL=11_00_06_00
ARG SOC=AM67A
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip wget ca-certificates libgomp1 libyaml-cpp0.7 graphviz \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 pyyaml \
        https://software-dl.ti.com/jacinto7/esd/tidl-tools/${REL}/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl

RUN mkdir -p /opt/tidl && cd /opt/tidl \
    && wget -q https://software-dl.ti.com/jacinto7/esd/tidl-tools/${REL}/TIDL_TOOLS/${SOC}/tidl_tools.tar.gz \
    && tar -xzf tidl_tools.tar.gz && rm tidl_tools.tar.gz \
    && cd tidl_tools && { [ -e libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so libvx_tidl_rt.so.1.0; }

ENV TIDL_TOOLS_PATH=/opt/tidl/tidl_tools \
    LD_LIBRARY_PATH=/opt/tidl/tidl_tools \
    SOC=am67a
WORKDIR /is
