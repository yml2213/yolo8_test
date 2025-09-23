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





数据侧 和 分类侧 已经可以了, 但是 定位侧 还有问题
定位需要 yolo训训练吗?  还是需要什么  目前的这几个都不好
