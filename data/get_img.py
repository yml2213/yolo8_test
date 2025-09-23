import argparse
import json
import os
import re
import subprocess
import time
import hashlib
from pathlib import Path
from urllib.parse import urlencode, urlparse, parse_qsl, urlunparse


def _run_curl(url: str, headers: dict[str, str], output_path: Path | None = None) -> str:
    cmd = [
        "curl",
        "-sS",
        "-X",
        "GET",
        url,
    ]
    for k, v in headers.items():
        cmd += ["-H", f"{k}: {v}"]
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["-o", str(output_path)]
        subprocess.run(cmd, check=True)
        return ""
    res = subprocess.run(cmd, check=True, capture_output=True)
    return res.stdout.decode("utf-8", errors="ignore")


def _parse_jsonp(text: str) -> dict:
    m = re.search(r"^[^(]+\((.*)\)\s*;?\s*$", text, re.S)
    payload = text if not m else m.group(1)
    return json.loads(payload)


def _update_query_param(url: str, overrides: dict[str, str]) -> str:
    u = urlparse(url)
    q = dict(parse_qsl(u.query, keep_blank_values=True))
    q.update(overrides)
    new_q = urlencode(q, doseq=True)
    return urlunparse((u.scheme, u.netloc, u.path, u.params, new_q, u.fragment))


def _join_static(path: str) -> str:
    base = "https://static.geetest.com"
    if not path:
        return base
    if path.startswith("http://") or path.startswith("https://"):
        return path
    if not path.startswith("/"):
        return f"{base}/{path}"
    return f"{base}{path}"


def _clean_url(u: str) -> str:
    u = _join_static(u)
    # 去掉查询串，规范化
    p = urlparse(u)
    return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))


def fetch_one(load_url: str, headers: dict[str, str]) -> dict:
    now_cb = str(int(time.time() * 1000))
    url = _update_query_param(load_url, {"callback": f"geetest_{now_cb}"})
    text = _run_curl(url, headers)
    return _parse_jsonp(text)


def download_file(file_url: str, dest: Path, headers: dict[str, str] | None = None) -> None:
    hdrs = headers or {}
    _run_curl(file_url, hdrs, output_path=dest)


def save_group(data: dict, out_dir: Path, keep_headers: dict[str, str]) -> Path:
    data_obj = data.get("data", {})
    lot = data_obj.get("lot_number", "")
    ts = time.strftime("%Y%m%d_%H%M%S")
    # 规范化 URL，构造稳定组 ID（避免重复保存同一组）
    imgs_path = data_obj.get("imgs", "")
    ques_paths = data_obj.get("ques", []) or []
    imgs_url = _clean_url(imgs_path)
    ques_urls = [_clean_url(p) for p in ques_paths]
    gid_src = "|".join([imgs_url] + ques_urls)
    gid = hashlib.md5(gid_src.encode("utf-8")).hexdigest()
    gid8 = gid[:8]

    # 若已保存过相同组，直接跳过
    seen_path = out_dir / "_seen_groups.json"
    seen = {}
    if seen_path.exists():
        try:
            seen = json.load(open(seen_path, "r", encoding="utf-8"))
        except Exception:
            seen = {}
    if gid in seen:
        # 返回已存在目录
        return out_dir / seen[gid]

    group_dir = out_dir / f"{ts}_{lot[:8]}_{gid8}"
    group_dir.mkdir(parents=True, exist_ok=True)

    imgs_ext = os.path.splitext(imgs_url.split("?")[0])[1] or ".jpg"
    imgs_file = group_dir / f"imgs{imgs_ext}"
    download_file(imgs_url, imgs_file, headers={"User-Agent": keep_headers.get("User-Agent", "")})

    saved_ques = []
    for i, qurl in enumerate(ques_urls, start=1):
        ext = os.path.splitext(qurl.split("?")[0])[1] or ".png"
        qfile = group_dir / f"ques_{i}{ext}"
        download_file(qurl, qfile, headers={"User-Agent": keep_headers.get("User-Agent", "")})
        saved_ques.append(str(qfile.name))

    meta = {
        "lot_number": lot,
        "captcha_type": data_obj.get("captcha_type"),
        "imgs": str(imgs_file.name),
        "ques": saved_ques,
        "imgs_url": imgs_url,
        "ques_urls": ques_urls,
        "group_id": gid,
        "process_token": data_obj.get("process_token"),
        "payload": data_obj.get("payload"),
        "created_at": ts,
    }
    with open(group_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # 更新索引
    seen[gid] = group_dir.name
    with open(seen_path, "w", encoding="utf-8") as f:
        json.dump(seen, f, ensure_ascii=False, indent=2)
    return group_dir


def main():
    parser = argparse.ArgumentParser(
        description="获取 Geetest v4 icon 验证码数据并保存图片"
    )
    parser.add_argument(
        "--count", type=int, default=1, help="需要获取的组数量"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/geetest_icon"),
        help="输出目录",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.6,
        help="每次请求之间的暂停秒数",
    )
    parser.add_argument(
        "--load-url",
        type=str,
        default=(
            "https://gcaptcha4.geetest.com/load?callback=geetest_1758463218954"
            "&captcha_id=78fa06349f6e1043d3e58849785657bc"
            "&challenge=cbbea3bf-4247-4c20-8c91-a897def00b7a"
            "&client_type=h5&lang=zh-cn"
        ),
        help="load 接口完整 URL（会自动替换 callback）",
    )
    parser.add_argument(
        "--cookie",
        type=str,
        default="captcha_v4_user=907222eb531e4b9d8a92c1bccc1bf443",
        help="请求时使用的 Cookie（可选）",
    )
    parser.add_argument(
        "--ua",
        type=str,
        default=(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 19_0 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 "
            "MicroMessenger/8.0.54(0x1800363a) NetType/WIFI Language/zh_CN "
            "miniProgram/wx6a9b43dd784dcb4b"
        ),
        help="User-Agent",
    )

    args = parser.parse_args()

    headers = {
        "User-Agent": args.ua,
        "Sec-Fetch-Site": "cross-site",
        "Sec-Fetch-Mode": "no-cors",
        "Accept-Language": "zh-CN,zh-Hans;q=0.9",
        "Sec-Fetch-Dest": "script",
    }
    if args.cookie:
        headers["Cookie"] = args.cookie

    args.out.mkdir(parents=True, exist_ok=True)

    saved = 0
    tries = 0
    while saved < args.count:
        tries += 1
        try:
            resp = fetch_one(args.load_url, headers)
        except subprocess.CalledProcessError as e:
            time.sleep(args.sleep)
            continue
        except json.JSONDecodeError:
            time.sleep(args.sleep)
            continue

        if resp.get("status") != "success":
            time.sleep(args.sleep)
            continue

        data_obj = resp.get("data", {})
        if data_obj.get("captcha_type") != "icon":
            time.sleep(args.sleep)
            continue

        group_dir = save_group(resp, args.out, keep_headers=headers)
        saved += 1
        print(f"saved {saved}/{args.count}: {group_dir}")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
