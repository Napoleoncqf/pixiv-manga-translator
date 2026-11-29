"""生成漫画翻译私有网关凭据（DPAPI 加密存本机），或输出服务器端 nginx include。

    venv-pipeline/Scripts/python -m webapp.setup_private             # 没有配置才生成
    venv-pipeline/Scripts/python -m webapp.setup_private --rotate    # 换一个新凭据（之后要重新部署 include）
    venv-pipeline/Scripts/python -m webapp.setup_private --print-nginx-include | ssh jd "umask 077; cat > ..."

--print-nginx-include 把含凭据的一行写到标准输出，只能直接管道给 ssh，不要显示在屏幕上或写进日志。
"""
from __future__ import annotations

import argparse
import secrets
import sys

from webapp.private_access import CONFIG_PATH, load_private_access, save_private_access


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rotate", action="store_true", help="生成新凭据覆盖旧的")
    group.add_argument("--print-nginx-include", action="store_true", help="输出 nginx include（含凭据）")
    args = parser.parse_args(argv)

    if args.print_nginx_include:
        access = load_private_access()
        if not access:
            print("还没有配置，先不带参数运行一次", file=sys.stderr)
            return 1
        if sys.stdout.isatty():
            print("拒绝把凭据打印到终端：请直接管道给 ssh", file=sys.stderr)
            return 1
        sys.stdout.write(f"proxy_set_header X-Manga-Gateway {access['token']};\n")
        return 0

    if CONFIG_PATH.exists() and not args.rotate:
        load_private_access()  # 校验能解密
        print(f"已有配置：{CONFIG_PATH}（要换凭据用 --rotate）")
        return 0
    save_private_access(secrets.token_urlsafe(48))
    print(f"已生成凭据并加密保存：{CONFIG_PATH}")
    print("下一步：把 nginx include 部署到服务器（见 website 仓库 docs/manga.md），然后重启漫画翻译服务。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
