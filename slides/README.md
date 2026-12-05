# slides：12 月 18 日汇报用的幻灯片

11 页，10 分钟汇报（讲稿总计约 9 分 30 秒，留 30 秒给 4 人衔接）+ 2 分钟问答。已按 `project(1).pdf` §3.1 评分细则补齐文献综述、核心数学建模、计算复杂度对比以及 4 位成员的分工与贡献位。

| 内容 | 位置 |
|---|---|
| 每页幻灯片的 HTML 源码（含英文讲稿 `<aside>`） | `deck/slides/*.html`，顺序见 `deck/deck.json` 的 `order` |
| 共用样式（1920×1080 版式、配色、公式样式） | `deck/deck.css` |
| 幻灯片里的八张实测图（4 张测试结果图 + 4 张数据/几何/算力叙事图） | `fig/*.png` |
| 测试结果画图脚本 / 叙事数据画图脚本 | `make_slide_figures.py`、`make_story_figures.py` |
| 组装与导出脚本（生成本地 HTML 与 16:9 PDF） | `build_presentation.py` |
| 本地可直接演示的网页版（支持方向键翻页、`N` 键看讲稿、`F` 键全屏） | `presentation.html` |
| 导出好的 16:9 汇报 PDF | `Group12_Presentation_MCE5901.pdf` |

## 修改成员姓名/内容后重新导出

1. 在 `deck/slides/*.html` 中将 `Speaker 1–4` / `[Name]` 替换为实际对应的同学姓名；
2. 运行以下命令重新生成本地 HTML 与 PDF：

```bash
python slides/build_presentation.py --pdf
```

如需重新画图（从测试集 run 0057 记录生成）：

```bash
python -I slides/make_slide_figures.py . results/20261126-2240_auto_test-0057 slides/fig
```

## 页面顺序与 4 人分工建议

1. 封面（含 4 段路线图与 4 人姓名学号） — Speaker 1
2. 研究问题与 SOTA 文献脉络（Coleri 2002 / Edfors 1998 / ChannelNet / ReEsNet / CeBed / Turan 2022 / Baur 2024） — Speaker 1
3. 数据：DICHASUS dichasus-005x、校准筛选与划分表 — Speaker 1
4. 数学建模：观测模型、NMSE、LMMSE（岭回归等价性）与 GMM 条件均值 — Speaker 2
5. 无泄露评估协议（全局缩放、分块选择与报告、配对 bootstrap、冻结后单次测试） — Speaker 2
6. 比较的方法与备选方案说明（为何不用 CNN、3×256 验证结果、为何引入空间维） — Speaker 3
7. 结果 1（测试集 0057）：LMMSE 比线性插值好 1.7–9.7 dB — Speaker 3
8. 结果 2（测试集 0057）：84 个设置中 0 个 MLP 变体优于 LMMSE — Speaker 3
9. 结果 3（测试集 0057）：SNR 假设错误的非对称代价与盲 MLP 鲁棒性 — Speaker 3
10. 结果 4（测试集 0057）：空频联合 GMM 增益（最高 +5.9 dB）与计算成本对比 — Speaker 4
11. 结论、局限与 4 位成员具体贡献汇总 — Speaker 4

幻灯片里的数字与报告 `report/main.tex` 第七节及 `results/20261126-2240_auto_test-0057/run.json` 严格一致。
