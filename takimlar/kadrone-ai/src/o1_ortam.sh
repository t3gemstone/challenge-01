# Jüri ve canlı panel aynı modeli seçer. Takım klasöründen yüklenir.
if [[ ${GEMMETRIC_CPU_ONLY:-0} == 1 ]]; then
    unset GEMMETRIC_TIDL
elif [[ $EUID == 0 && $(uname -m) == aarch64 && -f /opt/t3-edgeai-env ]]; then
    export GEMMETRIC_TIDL="${GEMMETRIC_TIDL:-$PWD/model/artifacts}"
    export GEMMETRIC_TIDL_DEBUG="${GEMMETRIC_TIDL_DEBUG:-0}"
fi
