#!/usr/bin/env bash
# 把线上服务从 Streamlit 切换成 FastAPI（uvicorn + nginx 反代）
# 用法：bash deploy/switch-to-api.sh
#
# 做的事：
#   1. 补齐依赖（python-multipart 等新增项）
#   2. 停掉 Streamlit 服务（note-kb），释放 chroma_db 的 SQLite 写锁
#   3. 安装并启动 FastAPI 服务（note-kb-api，单 worker）
#   4. 重装 nginx 站点配置（8501 → 127.0.0.1:8000），保留或生成访问密码
#   5. 自检 /health
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

log() { echo -e "\n\033[1;36m[$1]\033[0m $2"; }
warn() { echo -e "\033[1;33m[注意]\033[0m $1"; }
die() { echo -e "\033[1;31m[失败]\033[0m $1" >&2; exit 1; }

[[ "$(id -u)" -eq 0 ]] || die "请用 root 运行（sudo -i 之后再执行）"
[[ -f "$APP_DIR/api/main.py" ]] || die "找不到 $APP_DIR/api/main.py，请确认代码已上传"

log "1/6" "检查虚拟环境"
[[ -d "$APP_DIR/venv" ]] || die "缺少 venv，请先跑 bash deploy/bootstrap.sh"
# shellcheck disable=SC1091
source "$APP_DIR/venv/bin/activate"
cd "$APP_DIR"

log "2/6" "补齐依赖（含 python-multipart，上传接口必需）"
pip install -r requirements.txt -q -i https://mirrors.aliyun.com/pypi/simple/ \
  --retries 5 --timeout 60
python -c "import fastapi, uvicorn, multipart; print('  依赖自检通过：fastapi / uvicorn / python-multipart')"

log "3/6" "停止 Streamlit 服务（避免两个进程同时写 chroma_db）"
if systemctl list-unit-files | grep -q '^note-kb\.service'; then
  systemctl stop note-kb || true
  systemctl disable note-kb >/dev/null 2>&1 || true
  echo "  已停止并取消开机自启：note-kb（Streamlit）"
else
  echo "  未发现 note-kb 服务，跳过"
fi

log "4/6" "安装并启动 FastAPI 服务"
mkdir -p logs
sed "s#/root/note_knowledge_base#${APP_DIR}#g" \
  deploy/note-kb-api.service > /etc/systemd/system/note-kb-api.service
systemctl daemon-reload
systemctl enable note-kb-api >/dev/null 2>&1
systemctl restart note-kb-api

log "5/6" "配置 nginx 反向代理"
if [[ ! -f /etc/nginx/.htpasswd ]]; then
  PASS="$(openssl rand -base64 12 | tr -d '/+=' | cut -c1-12)"
  htpasswd -bc /etc/nginx/.htpasswd demo "$PASS"
  NEW_PASS="$PASS"
  warn "原先没有访问密码，已自动生成：用户名 demo / 密码 $PASS（请记下来）"
fi

install -m 644 deploy/nginx-note-kb.conf /etc/nginx/sites-available/note-kb
ln -sf /etc/nginx/sites-available/note-kb /etc/nginx/sites-enabled/note-kb
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl enable nginx >/dev/null 2>&1
systemctl reload nginx

log "6/6" "自检"
OK=""
for i in 1 2 3 4 5 6 7 8 9 10; do
  CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8000/health || true)"
  if [[ "$CODE" == "200" ]]; then OK="yes"; break; fi
  echo "  第 $i 次探测：$CODE（首次启动要加载向量库，慢是正常的）"
  sleep 3
done

if [[ -z "$OK" ]]; then
  echo "  最近日志："
  journalctl -u note-kb-api -n 40 --no-pager
  die "服务没起来，按上面的日志排查"
fi

echo "  /health 返回 200："
curl -s http://127.0.0.1:8000/health | sed 's/^/    /'

PUBLIC_IP="$(curl -s --max-time 5 https://api.ipify.org || echo 你的公网IP)"
cat <<EOF

================================================================
 切换完成：线上服务已由 Streamlit 换成 FastAPI

 访问地址： http://${PUBLIC_IP}:8501
 接口文档： http://${PUBLIC_IP}:8501/docs
 健康检查： http://${PUBLIC_IP}:8501/health
 用户名：   demo
EOF

if [[ -n "${NEW_PASS:-}" ]]; then
  echo " 密码：     ${NEW_PASS}（本次自动生成，请立即记录）"
else
  echo " 密码：     沿用 /etc/nginx/.htpasswd 中原有密码"
fi

cat <<EOF

 常用命令：
   systemctl status note-kb-api
   journalctl -u note-kb-api -f
   systemctl restart note-kb-api

 回滚到 Streamlit：
   systemctl stop note-kb-api && systemctl start note-kb
   （同时把 /etc/nginx/sites-available/note-kb 的 proxy_pass 改回 8502）
================================================================
EOF