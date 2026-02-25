# file thirdparty/torch_ngp/gridencoder/grid.py
# file thirdparty/torch_ngp/gridencoder/src/gridencoder.h
# file thirdparty/torch_ngp/gridencoder/src/gridencoder.cu

# # 2) install dos2unix if needed
# # sudo apt-get update
# # sudo apt-get install -y dos2unix

# # 3) convert the target files (and the patch file, harmless)
# dos2unix thirdparty/torch_ngp/gridencoder/grid.py
# dos2unix thirdparty/torch_ngp/gridencoder/src/gridencoder.h
# dos2unix thirdparty/torch_ngp/gridencoder/src/gridencoder.cu
# dos2unix metricgrids_custom_resolutions_rel.patch

# # 4) clean reject files from the failed attempt (optional but tidy)
# rm -f thirdparty/torch_ngp/gridencoder/*.rej
# rm -f thirdparty/torch_ngp/gridencoder/src/*.rej

# # 5) dry-run first (should say it would patch cleanly)
# patch --dry-run -p1 < metricgrids_custom_resolutions_rel.patch

# # 6) apply
# patch -p1 < metricgrids_custom_resolutions_rel.patch

cd thirdparty/torch_ngp/gridencoder
rm -rf build dist *.so **/*.so
pip uninstall -y gridencoder || true

export TORCH_CUDA_ARCH_LIST="7.0"   # V100
python -m pip install -v --no-build-isolation -e .