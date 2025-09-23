结论：现在“蓝框有、绿框少”主要是分类器不准。根因是训练集只用了 ques 的纯净小图（透明/白底），而推理时要识别的是大图里带背景、缩放、模糊、颜色扰动后的目标小图，存在明显域间差异。优先把分类器训练好，命中率就会上来。

  训练路线（先易后难）

  - 合成训练集（强烈建议）
      - 用题库 PNG（clusters/*.png）叠加到大图随机背景块上，制造“带背景”的小图，缓解域差。
      - 我已加脚本：scripts/gen_synth_dataset.py
  - 强化训练
      - 用合成集训练 resnet18/50，开启数据增强，跑足 20–30 轮。
      - 导出 ONNX 后接入 geetest_pipeline，再看绿框命中是否显著提升。
  - 后续再看检测
      - 如果蓝框偶尔不准，再考虑训练 YOLO 检测；否则目前 union/edge 回退即可。

  一步步命令

      1. 生成合成数据集（每类 60 张，可按机器算力调大到 100）
      - uv run python scripts/gen_synth_dataset.py --geetest-root data/geetest_icon --bank data/ques_bank --out classify_images_synth --per-class 60
      2. 训练分类器（开启增强，30 轮；无 GPU 可改 20 轮先看趋势）
      - uv run python scripts/train_classifier.py --data classify_images_synth --arch resnet18 --epochs 30 --batch 128 --augment
      - 产物：models/best_classifier.onnx、models/classes.txt
      3. 评估（保存候选框调试图，默认 union 检测）
      - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt --det-mode union --save-cands --limit 30
      - 查看 runs/geetest_infer/<sample_id>/cands.jpg（候选）和 vis.jpg（匹配）与 summary.json

  调参建议

  - 合成数量：per-class 60–100 是个不错的起点；总量约 6–10k 张，CPU 也能跑。
  - 数据增强已启用（裁剪/旋转/颜色扰动/翻转），适合图标类。若出现方向敏感图标（如“钩子、弓箭”），可把翻转概率降到 0.1。
  - 学习率/优化器：默认 SGD lr=0.01 已可；想更稳可试 AdamW lr=3e-4（我可替你加开关）。
  - 架构：resnet18 足够快；若 18 训练良好再尝试 resnet50 提升上限。
  - 持续采集：样本稀的类别再跑一次 auto_collect 补齐；合成器会自动扩展到新类。

  为什么不直接用 ques 原图训练

  - ques 是透明或白底的“干净图标”，与大图目标“有背景/缩放/模糊/色偏”的分布差距大；合成能快速弥合差距。现实中“绿框少”绝大部分来自这个域差。

  需要我把 geetest_pipeline 增强为输出 summary.csv（每组命中数/耗时/检测模式），或在训练脚本里加入更多增强（如 RandomErasing、Cutout）吗？我可以继续补上。
  



  - 生成合成分类集（建议先小批量验证，再放大）
      - uv run python scripts/gen_synth_dataset.py --geetest-root data/geetest_icon --bank data/ques_bank --out classify_images_synth --per-class 60 --size 128
      - 生成后可快速查看规模：
          - rg --files classify_images_synth | wc -l
          - ls -1 -d classify_images_synth/*/ | wc -l
  - 训练分类器（开启数据增强，建议 20–30 轮）
      - uv run python scripts/train_classifier.py --data classify_images_synth --arch resnet18 --epochs 30 --batch 128 --augment --out models
      - 产物：models/best_classifier.onnx、models/classes.txt
  - 推理评估（保存候选框调试图）
      - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt --det-mode union --save-cands --limit 30
      - 看每组：runs/geetest_infer/<sample_id>/cands.jpg（蓝框候选）与 vis.jpg（绿框匹配）

  如果仍有问题

  - 蓝框位置基本对但绿框少：继续增大训练轮次或改 resnet50；可把 per-class 提到 100。
  - 蓝框不准：切换模式试试
      - --det-mode edge（黑白图标多时更好）
      - --det-mode hsv（彩色图标多时更好）
  - 有 YOLO 权重时优先用：
      - … --det-weights runs/detect/train/weights/best.pt

  想要我再加一个 summary.csv（统计每组命中数/耗时/检测模式）便于比较不同配置吗？我可以补上。



uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt --det-mode edge --save-cands
      - 若绿框仍偏少，可把 --det-mode 改为 edge 再试；或使用 YOLO 权重替换检测。





已按你的需求完成两项增强，并附使用教程。

  增强内容

  - geetest_pipeline 模板匹配可调参数
      - 新增参数：
          - --tpl-scales '0.7,0.8,0.9,1.0,1.1' 自定义缩放列表
          - --tpl-angles '-10,-5,0,5,10' 自定义旋转角度列表（度）
          - --tpl-min-score 最小匹配分（默认 0.5）
          - --cls-min-prob 分类最小概率（默认 0.4）
          - --fallback 'template,union' 命中不足 3 时依次尝试
      - 结果汇总新增 CSV：
          - runs/geetest_infer/summary.csv，包含 sample_id、n_matches、avg_score、mode
  - 一键“导出YOLO→训练→评估”脚本支持透传模板参数
      - scripts/oneclick_train_detector.py 新增：
          - --tpl-scales, --tpl-angles 传给模板生成与评估
          - 评估阶段仍使用 YOLO + 分类器，并在命中不足时 fallback 到 template

  使用教程

  - 一键执行（推荐，包含模板定位→导出数据集→训练YOLO→评估→统计）
      - uv run python scripts/oneclick_train_detector.py --generate-template --tpl-min-score 0.6 --tpl-scales "0.7,0.8,0.9,1.0,1.1" --tpl-angles "-10,-5,0,5,10" --epochs 100 --device cpu
      - 参数说明：
          - --generate-template: 先用模板模式生成 runs/geetest_infer（你也可跳过此步，使用已有结果）
          - --tpl-min-score: 模板匹配分阈值（越高框越准，但可能漏）
          - --tpl-scales/--tpl-angles: 控制模板搜索范围（场景差异大时可适当加宽，例如 scales 到 0.6–1.3，angles 到 ±15）
          - 训练参数：--weights yolov8n.pt（默认），--epochs 100，--imgsz 640，--batch 16，--device cpu|cuda:0|mps
          - 评估结果目录：runs/geetest_infer_yolo（含 summary.json 和 summary.csv）
  - 单独评估 pipeline（跳过训练，观察参数效果）
      - 模板定位（直接看参数影响）：
          - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --det-mode template --tpl-min-score 0.6 --tpl-scales "0.7,0.8,0.9,1.0,1.1" --tpl-angles "-10,-5,0,5,10" --save-cands
      - YOLO + 分类器（模板兜底）：
          - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer_yolo --det-weights runs/detect/train/weights/best.pt --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt
  --save-cands --fallback template --tpl-scales "0.7,0.8,0.9,1.0,1.1" --tpl-angles "-10,-5,0,5,10"

  如何调参

  - 若模板仍偶发偏移：
      - 提高 --tpl-min-score 到 0.55–0.65 过滤弱匹配；
      - 略加宽 --tpl-scales（如 0.6–1.3）与 --tpl-angles（如 ±15）；
      - 使用 --fallback union 增加成功率。
  - YOLO 训练收敛后应作为主定位器，模板作兜底：
      - 召回仍低时，继续采集扩充或少量人工修正伪标签再重训。

  产物与检查

  - 导出数据集：yolo_icon_dataset/（images/labels 与 yolo_icon.yaml）
  - YOLO权重：runs/detect/train/weights/best.pt
  - 评估输出：runs/geetest_infer_yolo/vis.jpg、cands.jpg、result.json、summary.{json,csv}
  - 全局统计（可选）：uv run python scripts/analyze_infer_results.py --root runs/geetest_infer_yolo

  需要我再加一个 ORB/SIFT 特征点定位模式（对强纹理背景有优势）作为额外备选吗？也可以把 geetest_pipeline 的 scales/angles 默认范围写入 具体实施计划.md 方便团队协作。



