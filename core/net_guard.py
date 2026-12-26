"""网络健壮性工具：给大模型调用加「重试 + 友好报错」。

背景：DashScope 的域名解析偶尔会失败（socket.gaierror: [Errno 11001] getaddrinfo failed），
常见诱因是 VPN / 虚拟网卡改写了 DNS、或 Wi-Fi 抖动。这类错误是瞬时的，
原代码没有重试，一次失败就会让整条链路崩掉，所以这里统一兜住。

用法：
    from core.net_guard import with_retry_runnable
    llm = with_retry_runnable(ChatTongyi(model=..., api_key=...))
之后 `prompt | llm | parser` 的写法完全不变。
"""
from __future__ import annotations

import socket
import time
from typing import Any

import requests
from langchain_core.runnables import Runnable, RunnableLambda

# 需要重试的「网络类」异常：DNS 解析失败、连接失败、超时。
# 注意不要放裸 OSError：FileNotFoundError / PermissionError / IsADirectoryError
# 都是它的子类，会把「本地文件问题」当成网络抖动重试 4 次（约 14 秒），
# 最后抛出的还是「DNS 解析失败」提示，把真正的错误盖住了，反而更难排查。
# 真正的连接类错误 ConnectionResetError / BrokenPipeError 是 ConnectionError 的子类，
# 已经由下面的 ConnectionError 覆盖，不需要再写 OSError。
NET_ERRORS = (
    socket.gaierror,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    ConnectionError,
    TimeoutError,
)

FRIENDLY_TIP = (
    "无法连接阿里云百炼服务（dashscope.aliyuncs.com），通常是本机 DNS 解析失败。\n"
    "请依次排查：\n"
    "1) 关闭 Radmin VPN、校园/公司 SSL VPN 等虚拟网卡软件后重试；\n"
    "2) 命令行执行 ipconfig /flushdns 清空 DNS 缓存；\n"
    "3) 把 Wi-Fi 的 DNS 改成 223.5.5.5 / 223.6.6.6 后重试；\n"
    "4) 浏览器能打开 https://dashscope.aliyuncs.com 说明网络已恢复，直接重跑即可。"
)


class LLMCallError(RuntimeError):
    """重试耗尽后的统一异常，方便上层捕获并展示友好提示。"""


def call_with_retry(fn, *args, attempts: int = 4, base_delay: float = 2.0, **kwargs):
    """执行 fn，遇到网络异常按 2s / 4s / 8s 退避重试；非网络异常立即抛出。"""
    last_error: Exception | None = None
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except NET_ERRORS as e:  # 只重试网络问题，解析错误等不重试
            last_error = e
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i))
    raise LLMCallError(FRIENDLY_TIP) from last_error


def with_retry_runnable(runnable: Runnable, attempts: int = 4, base_delay: float = 2.0) -> Runnable:
    """把任意 Runnable 包一层重试，保持 `prompt | llm | parser` 的用法不变。"""

    def _invoke(input_: Any, *args, **kwargs):
        return call_with_retry(
            runnable.invoke, input_, *args, attempts=attempts, base_delay=base_delay, **kwargs
        )

    return RunnableLambda(_invoke)


def check_dashscope_dns(host: str = "dashscope.aliyuncs.com") -> tuple[bool, str]:
    """启动自检：域名能否解析。返回 (是否正常, 说明文字)。"""
    try:
        infos = socket.getaddrinfo(host, 443)
        ips = sorted({info[4][0] for info in infos})
        return True, f"{host} 解析正常：{', '.join(ips[:3])}"
    except socket.gaierror as e:
        return False, f"{host} 解析失败（{e}）。\n{FRIENDLY_TIP}"
