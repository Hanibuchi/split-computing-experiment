#!/bin/bash
# =====================================================================
# scripts/nack_calibrate.py（NACK ポリシー rdo の校正値を測る）を研究室の Slurm クラスタで実行するジョブスクリプト。
#   配列ジョブで、設定の targets の 1 つずつを別々のジョブとして並列に動かす。
#   結果は target ごとの JSON として OUT（既定 runs/nack_calibration）に入る（ファイルを共有しないので、書き込みはぶつからない）。
#   評価（packet_loss.sbatch）は、全ての target の校正が終わってから投げる。
#
#   リポジトリのトップで投げる（ログの出力先 runs/slurm/ は先に作っておく）:
#     mkdir -p runs/slurm
#     CONFIG=configs/packet_loss_ucf101_nack_rdo.yaml sbatch --array=0-3 scripts/slurm/nack_calibrate.sbatch
#     CONFIG=configs/packet_loss_ucf101_nack_rdo.yaml EXTRA="--clips 2" sbatch --array=0 scripts/slurm/nack_calibrate.sbatch   # 動作確認
#
#   環境変数:
#     CONFIG  設定ファイル（既定 configs/packet_loss_ucf101_nack_rdo.yaml）
#     OUT     出力フォルダ（既定 runs/nack_calibration。設定の nack_calibration と同じにする）
#     EXTRA   nack_calibrate.py にそのまま渡す追加の引数（--clips 2 など。空白区切り）
#     VENV    有効にする仮想環境（既定 .venv）
#     ALLOW_CPU  GPU が使えないノードに当たったときの動き（packet_loss.sbatch と同じ。既定 0 で投げ直す）
# =====================================================================

#SBATCH -J nack_calibrate
#SBATCH -p GPU                      # GPU のあるノード。GRES は未設定なので --gres は付けない
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 1-00:00:00
#SBATCH --array=0-3                 # 配列の番号 = 設定の targets の番号
#SBATCH -o runs/slurm/%x_%A_%a.out
#SBATCH -e runs/slurm/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

CONFIG="${CONFIG:-configs/packet_loss_ucf101_nack_rdo.yaml}"
OUT="${OUT:-runs/nack_calibration}"
EXTRA="${EXTRA:-}"
VENV="${VENV:-.venv}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
export ALLOW_CPU="${ALLOW_CPU:-0}"
export CONFIG OUT EXTRA VENV

set -f
read -ra extra_args <<< "$EXTRA"
set +f

cmd=(python scripts/nack_calibrate.py --config "$CONFIG" --target "$TASK" --out "$OUT" ${extra_args[@]+"${extra_args[@]}"})
echo "=== $(date '+%F %T') ジョブ ${SLURM_JOB_ID:-なし}（配列 ${TASK}）: $(hostname)"
echo "コマンド: ${cmd[*]}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi

source scripts/slurm/activate_venv.sh "$VENV" scripts/slurm/nack_calibrate.sbatch
"${cmd[@]}"
