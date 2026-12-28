#!/usr/bin/env bash
# Huấn luyện HMM tiếng Việt bằng SphinxTrain (Linux, macOS hoặc WSL).
#   python -m xltn.asr.corpus --fleurs ... --vsc ... --out build/asr
#   scripts/train_asr.sh build/asr
# Cần: git, cmake, gcc, perl. Biến SPHINXTRAIN trỏ tới bản đã biên dịch nếu có.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(realpath "${1:?Thiếu thư mục do xltn.asr.corpus tạo ra}")
sphinxtrain=${SPHINXTRAIN:-$root/build/sphinxtrain}
jobs=$(nproc 2>/dev/null || echo 2)
cd "$root"
read -r size senones densities lda <<< "$(python -c '
from xltn.config import CONFIG
from xltn.asr.features import SIZE
t = CONFIG["asr"]["train"]
print(SIZE, t["tied_states"], t["densities"], t["lda_dimension"])')"

if [ ! -x "$sphinxtrain/build/bw" ]; then
  git clone --depth 1 https://github.com/cmusphinx/sphinxtrain "$sphinxtrain"
  cmake -S "$sphinxtrain" -B "$sphinxtrain/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$sphinxtrain/build" -j "$jobs"
fi

cd "$work"
python "$sphinxtrain/scripts/sphinxtrain" -t vi setup
set_cfg() { perl -pi -e "s|^\\\$$1\\s*=.*|\\\$$1 = $2;|" etc/sphinx_train.cfg; }
set_cfg CFG_VECTOR_LENGTH "$size"
set_cfg CFG_N_TIED_STATES "$senones"
set_cfg CFG_LDA_MLLT "'yes'"
set_cfg CFG_LDA_DIMENSION "$lda"
set_cfg CFG_NPART "$jobs"
set_cfg CFG_QUEUE_TYPE '"Queue::POSIX"'
perl -pi -e "s|CFG_FINAL_NUM_DENSITIES = 8;|CFG_FINAL_NUM_DENSITIES = $densities;|" etc/sphinx_train.cfg

# Đặc trưng do xltn.asr.features tính sẵn nên bỏ bước comp_feat của SphinxTrain.
python "$sphinxtrain/scripts/sphinxtrain" -s verify,lda_train,mllt_train,vector_quantize,ci_hmm,cd_hmm_untied,buildtrees,prunetree,cd_hmm_tied run

out=$root/models/asr/hmm
rm -rf "$out"
mkdir -p "$out"
cp "model_parameters/vi.cd_cont_$senones"/* "$out/"
printf -- '-ceplen %s\n-ncep %s\n' "$size" "$size" >> "$out/feat.params"  # đặc trưng có thêm cao độ
echo "Đã lưu mô hình vào $out"
