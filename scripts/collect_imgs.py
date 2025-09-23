import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="收集 data/geetest_icon 下各组的 imgs.jpg，顺序编号保存到 data/imgs")
    parser.add_argument("--src", type=Path, default=Path("data/geetest_icon"), help="源目录（各组所在目录）")
    parser.add_argument("--out", type=Path, default=Path("data/imgs"), help="输出目录")
    parser.add_argument("--start", type=int, default=1, help="起始编号")
    parser.add_argument("--strict", action="store_true", help="严格只接受 imgs.jpg，不存在则跳过")
    args = parser.parse_args()

    groups = [p for p in sorted(args.src.iterdir()) if p.is_dir()]
    args.out.mkdir(parents=True, exist_ok=True)

    mapping = {}
    idx = args.start
    for g in groups:
        img = g / "imgs.jpg"
        if not img.exists():
            if args.strict:
                continue
            # 非严格模式尝试其他扩展名
            for name in ["imgs.png", "imgs.jpeg", "imgs.webp", "imgs"]:
                alt = g / name
                if alt.exists():
                    img = alt
                    break
            else:
                continue

        dst = args.out / f"{idx}.jpg"
        # 不考虑保留原扩展，统一为 .jpg 以满足“imgs.jpg”要求
        shutil.copy2(img, dst)
        mapping[str(idx)] = {"src_group": str(g), "src_file": str(img)}
        idx += 1

    with open(args.out / "index.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"done. copied {len(mapping)} files to {args.out}")


if __name__ == "__main__":
    main()

