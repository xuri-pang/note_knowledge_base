#!/usr/bin/env bash
# 一键部署：swap + Python 环境 + venv 依赖 + systemd 托管
# 用法：bash deploy/bootstrap.sh
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY_BIN="${PY_BIN:-python3}"

log() { echo -e "\n\033[1;36m[$1]\033[0m $2"; }
die() { echo -e "\033[1;31m[失败]\033[0m $1" >&2; exit 1; }

[[ "$(id -u)" -eq 0 ]] || die "请用 root 运行（sudo -i 之后再执行）"
[[ -f "$APP_DIR/app.py" ]] || die "找不到 $APP_DIR/app.py，请确认在项目根目录下运行"

log "1/7" "环境信息"
echo "  项目目录: $APP_DIR"
echo "  系统: $(. /etc/os-release && echo "$PRETTY_NAME")"
echo "  物理内存: $(free -m | awk '/^Mem:/{print $2}')MB"

log "2/7" "配置 swap（2核2G 机器必须做，否则 pip 安装会被 OOM 杀掉）"
if swapon --show | grep -q .; then
  echo "  已有 swap，跳过："
  free -h | sed 's/^/  /'
else
  fallocate -l 4G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=4096 status=none
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null
  swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  echo "  已创建 4G swap 并写入 /etc/fstab（重启后仍生效）"
fi

log "3/7" "安装系统依赖"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y -qq
apt-get install -y -qq python3 python3-venv python3-pip git curl nginx apache2-utils
echo "  python3: $($PY_BIN --version 2>&1)"

log "4/7" "创建虚拟环境并安装依赖（8~15 分钟，慢是在 swap 上跑，正常）"
cd "$APP_DIR"
mkdir -p logs upload_tmp
[[ -d venv ]] || "$PY_BIN" -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate
pip install -U pip -q -i https://mirrors.aliyun.com/pypi/simple/
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ \
  --retries 5 --timeout 60
python -c "import streamlit, chromadb, langchain_chroma; print('  依赖自检通过')"

log "5/7" "检查 .env"
if [[ ! -f .env ]]; then
  cp .env.example .env
  die ".env 已从模板生成，请编辑填入真实 Key 后重新运行：\n  vim $APP_DIR/.env"
fi
grep -qE '^DASHSCOPE_API_KEY=sk-[A-Za-z0-9]{10,}' .env || die ".env 里的 DASHSCOPE_API_KEY 看起来没填，请检查"
echo "  Key 已就位"

log "6/7" "检查知识库数据"
if [[ -d chroma_db ]] && [[ -n "$(ls -A chroma_db 2>/dev/null)" ]]; then
  echo "  chroma_db 已有数据：$(du -sh chroma_db | cut -f1)"
else
  echo "  \033[1;33m警告\033[0m chroma_db 为空，上线后需在页面「上传笔记」重新入库"
fi

log "7/7" "安装并启动 systemd 服务（开机自启 + 崩溃自动拉起）"
sed "s#/root/note_knowledge_base#${APP_DIR}#g; s#^User=root#User=root#" \
  deploy/note-kb.service > /etc/systemd/system/note-kb.service
systemctl daemon-reload
systemctl enable note-kb >/dev/null 2>&1
systemctl restart note-kb
sleep 6

if systemctl is-active --quiet note-kb; then
  log "完成" "服务已启动"
else
  echo "  服务未能启动，最近日志："
  journalctl -u note-kb -n 30 --no-pager
  die "启动失败，按上面的日志排查（见 deploy/README-deploy.md 报错对照表）"
fi

PUBLIC_IP="$(curl -s --max-time 5 https://api.ipify.org || echo 你的公网IP)"
cat <<EOF

================================================================
 部署完成

 访问地址： http://${PUBLIC_IP}:8501
 实时日志： journalctl -u note-kb -f
 文件日志： tail -f ${APP_DIR}/logs/systemd.log
 重启服务： systemctl restart note-kb
 停止服务： systemctl stop note-kb

 提醒：若打不开，先去云控制台「防火墙/安全组」放行 8501 端口
================================================================
EOF
