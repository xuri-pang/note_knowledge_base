#!/usr/bin/env bash
# 启用 nginx 反代 + 访问密码（防止公开链接被人刷光模型额度）
# 用法：bash deploy/enable-auth.sh
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

[[ "$(id -u)" -eq 0 ]] || { echo "请用 root 运行"; exit 1; }

read -rp "设置访问用户名（直接回车用 demo）: " UNAME
UNAME="${UNAME:-demo}"

echo "接下来会要求输入两次密码"
htpasswd -c /etc/nginx/.htpasswd "$UNAME"

install -m 644 "$APP_DIR/deploy/nginx-note-kb.conf" /etc/nginx/sites-available/note-kb
ln -sf /etc/nginx/sites-available/note-kb /etc/nginx/sites-enabled/note-kb
rm -f /etc/nginx/sites-enabled/default

nginx -t
systemctl enable nginx >/dev/null 2>&1
systemctl reload nginx

PUBLIC_IP="$(curl -s --max-time 5 https://api.ipify.org || echo 你的公网IP)"
cat <<EOF

================================================================
 已启用访问密码

 访问地址： http://${PUBLIC_IP}:8501
 用户名：   ${UNAME}
 密码：     刚才你输入的密码

 关闭密码保护：
   rm /etc/nginx/sites-enabled/note-kb && systemctl reload nginx
 修改密码：
   htpasswd /etc/nginx/.htpasswd ${UNAME}
================================================================
EOF
