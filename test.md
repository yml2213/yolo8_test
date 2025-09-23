python3 scripts/auto_collect_samples.py --batch 10 --patience 5 --build-dataset

python3 scripts/auto_collect_samples.py --batch 5 --patience 2 --build-dataset




 请在本机执行评估

  - 先跑少量样本验证
      - python3 scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt --limit 10
  - 跑全部样本
      - python3 scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt
  - 有 YOLO 检测权重的话可加速且更稳：
      - … --det-weights runs/detect/train/weights/best.pt

  查看结果

  - 单组可视化：runs/geetest_infer/<sample_id>/vis.jpg
  - 详情 JSON：runs/geetest_infer/<sample_id>/result.json
  - 汇总：runs/geetest_infer/summary.json（记录各样本匹配条目数）

  建议下一步提升

  - 训练轮次：改为 20–30 轮，或用 --arch resnet50 提升上限
      - python3 scripts/train_classifier.py --data classify_images --arch resnet18 --epochs 30 --batch 64 --out models
  - 如有误识别：
      - 检查/补充 data/ques_bank/classes.json 中的类名准确性
      - 扩充样本：继续一键采集，直到簇数/类别样本数更均衡
      - 增加数据增强（我可帮你在训练脚本里加常用增强）

  需要我把 geetest_pipeline 的评估统计（按样本耗时、是否命中全部3个）也输出到 CSV 吗？我可以加一个 summary.csv 生成器，方便你快速浏览整体效果。



uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt --limit 10
