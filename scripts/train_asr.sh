#!/usr/bin/env bash
# Huấn luyện mô hình HMM tiếng Việt bằng SphinxTrain (Linux, macOS hoặc WSL).
#   scripts/train_asr.sh data/VSC_FU
# Cần: git, cmake, gcc, perl, python. Biến SPHINXTRAIN trỏ tới bản đã biên dịch nếu có.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
source_dir=$(realpath "${1:?Thiếu đường dẫn tới thư mục VSC_FU}")
work=$root/build/asr
sphinxtrain=${SPHINXTRAIN:-$root/build/sphinxtrain}
senones=${SENONES:-100}
densities=${DENSITIES:-16}
jobs=$(nproc 2>/dev/null || echo 2)

if [ ! -x "$sphinxtrain/build/bw" ]; then
  git clone --depth 1 https://github.com/cmusphinx/sphinxtrain "$sphinxtrain"
  cmake -S "$sphinxtrain" -B "$sphinxtrain/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$sphinxtrain/build" -j "$jobs"
fi

rm -rf "$work"
mkdir -p "$work"
cd "$root"
python -m xltn.asr.prepare "$source_dir" "$work"

cd "$work"
python "$sphinxtrain/scripts/sphinxtrain" -t vi setup

# Dữ liệu 8 kHz nên đổi dải lọc; HMM liên tục, mỗi trạng thái là một GMM.
set_cfg() { perl -pi -e "s|^\\\$$1\\s*=.*|\\\$$1 = $2;|" etc/sphinx_train.cfg; }
set_cfg CFG_WAVFILE_SRATE 8000.0
set_cfg CFG_NUM_FILT 20
set_cfg CFG_LO_FILT 200
set_cfg CFG_HI_FILT 3500
set_cfg CFG_N_TIED_STATES "$senones"
set_cfg CFG_NPART "$jobs"
set_cfg CFG_QUEUE_TYPE '"Queue::POSIX"'
perl -pi -e "s|CFG_FINAL_NUM_DENSITIES = 8;|CFG_FINAL_NUM_DENSITIES = $densities;|" etc/sphinx_train.cfg

python "$sphinxtrain/scripts/sphinxtrain" -s comp_feat,verify,vector_quantize,ci_hmm,cd_hmm_untied,buildtrees,prunetree,cd_hmm_tied run

out=$root/models/asr
rm -rf "$out"
mkdir -p "$out"
cp -r "model_parameters/vi.cd_cont_$senones" "$out/hmm"
cp etc/vi.dic etc/vi.gram "$out/"
echo "Đã lưu mô hình vào $out"
