命令备选（分步跑，便于检查）

  - 生成模板定位（更宽松阈值，保存候选图以排查）：
      - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer --det-mode template --tpl-min-score 0.4 --tpl-scales=0.7,0.8,0.9,1.0,1.1 --tpl-angles=-10,-5,0,5,10 --fallback union --save-cands
  - 导出 YOLO（过滤无匹配）：
      - uv run python scripts/export_yolo_dataset_from_template.py --results-root runs/geetest_infer --data-root data/geetest_icon --bank data/ques_bank --out yolo_icon_dataset --class-mode one --min-matches 1
  - 训练 YOLO：
      - uv run python scripts/train_yolo_detector.py --data yolo_icon_dataset/yolo_icon.yaml --model yolov8n.pt --epochs 10 --imgsz 640 --batch 16 --device mps
  - 评估：
      - uv run python scripts/geetest_pipeline.py --root data/geetest_icon --out runs/geetest_infer_yolo --det-weights runs/detect/train/weights/best.pt --cls-onnx models/best_classifier.onnx --cls-classes models/classes.txt
  --fallback template --save-cands
  - 统计：
      - uv run python scripts/analyze_infer_results.py --root runs/geetest_infer_yolo
