"""备用翻译后端：OpenAI 兼容的 chat/completions（默认硅基流动），Gemini 重试用完后才用。

配置（.env）：TRANSLATE_FALLBACK_MODEL 留空即不启用；地址、密钥复用 LLM_BASE_URL / LLM_API_KEY。
请求不走系统代理：备用接口在国内，直连正好绕开让 Gemini 断线的那段代理链路。
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

# 连不上或连接被中途断开时的重连间隔（秒）；读超时不重连，那是已经等满了 timeout
NETWORK_RETRY_DELAYS = (5, 15)


class FallbackError(RuntimeError):
    """备用模型没拿到可用结果。消息里只有模型名、HTTP 码和异常类型，不带密钥和响应正文。"""


DEFAULT_TIMEOUT = 420  # Kimi-K2.6 实测一页 130–300 秒


def fallback_models(env=None) -> list[str]:
    """TRANSLATE_FALLBACK_MODEL 可写多个，逗号分隔，按顺序尝试。"""
    env = os.environ if env is None else env
    return [m.strip() for m in (env.get("TRANSLATE_FALLBACK_MODEL") or "").split(",") if m.strip()]


def fallback_timeout(env=None) -> int:
    env = os.environ if env is None else env
    try:
        return max(30, int(env.get("TRANSLATE_FALLBACK_TIMEOUT") or DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


def fallback_configured(env=None) -> bool:
    env = os.environ if env is None else env
    return bool(fallback_models(env) and env.get("LLM_BASE_URL") and env.get("LLM_API_KEY"))


def _session():
    s = requests.Session()
    s.trust_env = False  # 不读 HTTPS_PROXY，直连
    return s


def parse_json_text(text: str):
    """剥掉思考段和 ```json 代码块后解析；解析不了抛 FallbackError。"""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise FallbackError("备用模型返回的不是合法 JSON")


def fallback_json(messages, *, model, schema_hint="", temperature=0.1, max_tokens=8000, timeout=None,
                  session=None, sleep=time.sleep, env=None):
    """调一个备用模型，返回解析好的 JSON。messages 用 OpenAI 写法（text / image_url 的 data URL）。

    schema_hint 附在最后一条用户消息末尾，说明要返回的 JSON 结构（OpenAI 兼容接口未必支持 responseSchema）。
    """
    env = os.environ if env is None else env
    timeout = timeout or fallback_timeout(env)
    if not (model and env.get("LLM_BASE_URL") and env.get("LLM_API_KEY")):
        raise FallbackError("没有配置备用模型")
    if schema_hint:
        messages = [dict(m) for m in messages]
        last = messages[-1]
        content = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        last["content"] = list(content) + [{"type": "text", "text": schema_hint}]
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
               "response_format": {"type": "json_object"}, "stream": False}
    url = env["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {env['LLM_API_KEY']}"}
    session = session or _session()
    # 异常一律只报类型：requests 的异常文本可能带请求头（比如 InvalidHeader 会带上 Authorization）
    for delay in (*NETWORK_RETRY_DELAYS, None):
        try:
            r = session.post(url, json=payload, headers=headers, timeout=timeout)
            break
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
            if delay is None:
                raise FallbackError(f"备用模型 {model} 网络错误: {type(e).__name__}") from None
            sleep(delay)
        except Exception as e:  # 包括 InvalidHeader（密钥里有换行之类的配置问题）
            raise FallbackError(f"备用模型 {model} 请求失败: {type(e).__name__}") from None
    if r.status_code != 200:
        raise FallbackError(f"备用模型 {model} HTTP {r.status_code}")
    try:
        data = r.json()
    except Exception:
        raise FallbackError(f"备用模型 {model} 响应不是 JSON") from None
    choices = data.get("choices") if isinstance(data, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise FallbackError(f"备用模型 {model} 响应格式不对")
    if choice.get("finish_reason") not in (None, "stop"):
        raise FallbackError(f"备用模型 {model} 未正常结束（被截断或拦截）")
    return parse_json_text(content)
