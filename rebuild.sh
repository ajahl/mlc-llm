source ../emsdk/emsdk_env.sh

rm -rf ./web/dist
rm -rf ./3rdparty/tvm/web/dist

./web/prep_emcc_deps.sh