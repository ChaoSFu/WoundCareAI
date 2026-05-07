# Prompt 标注 Web 工具

该工具用于 Stage 1–2 的轻量级伤口定位标注和预标注修正。当前页面已经整合成一条闭环流程：

1. 在原始图片上标记 `Box`、正点、负点。
2. 在页面中直接触发 SAM2 对当前图片进行预标注。
3. 对 SAM2 预标注 mask 进行人工精修，并保存为 refined mask。

如果预标注效果不理想，可以反复回到第 1 步调整 prompt，再重新运行第 2 步。

Prompt 信息包括：

- `bounding_box`：限定伤口大致位置。
- 正点：确认属于伤口的点。
- 负点：确认不属于伤口的点。

这些提示会保存为 JSON 文件，并可直接传给 `run_sam2.sh --prompts-json`。页面内的 `运行 SAM2 预标注` 按钮也是基于同一份 prompt JSON 调用 SAM2。

## 技术栈

当前版本已经升级为 **FastAPI + Vue3（页面壳）**：

- 后端：`FastAPI` 提供 records / prompts / runtime / image / mask / polygon / refined-mask / run-sam2 接口。
- 前端：`Vue3` 单页页面承载三步流程界面，核心画布交互逻辑拆到独立前端脚本中。
- 静态资源目录：`/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/webapp`

说明：当前仓库里采用的是“Vue3 页面壳 + 独立 Canvas 控制器”的迁移方案，优先保证现有标注/预标注/精修流程平稳迁移；后续如果还要继续扩展，可以再把控制器逻辑逐步拆成更细的 Vue 组件。

当前页面默认通过 CDN 加载 Vue3 浏览器构建；如果后续需要完全离线部署，可以再把 Vue3 runtime vendor 到仓库静态目录中。

## 图像导入

图像列表顶部新增了 `导入图片` 按钮，支持一次选择多张图片批量导入。

导入规则：

- 支持常见图片格式：`png`、`jpg`、`jpeg`、`tif`、`tiff`、`bmp`。
- 导入后的图片会复制到 `--import-output-dir` 指定目录。
- 页面会自动为每张图片生成唯一 `image_id`，并追加写入当前 manifest。
- 若上传文件名与现有 manifest 中任一图片文件名相同，会直接拒绝导入，避免重复图片混入。
- 新导入的图片会立刻出现在左侧图像列表中，并自动选中第一张新导入图片。
- 左侧图像列表会按导入日期自动分组，最新导入的日期卡片排在最前面；点击日期卡片可以展开或收起该批次图片。
- 通过 Web 导入的图片会在图像列表中显示 `删除` 按钮；删除时会弹窗二次确认，并同步移除 manifest 记录、prompt 以及相关导入产物。

默认导入目录：

```text
data/processed/segmentation/imported_images
```

如果需要自定义导入落盘位置，可以在启动服务时指定：

```bash
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --refined-output-dir data/processed/segmentation/refined_masks_web \
  --import-output-dir data/processed/segmentation/imported_images \
  --host 127.0.0.1 \
  --port 7861
```

说明：批量上传依赖 `python-multipart`，已在基础依赖中声明。

## 适用场景

当自动 ROI + SAM2 出现以下问题时，建议使用该工具：

- 分割区域明显过大。
- mask 扩展到正常皮肤、尺子、手套或背景布。
- 自动 ROI 找到错误区域。
- 伤口能被覆盖，但边界不够集中。

## 启动方式

如果只做 prompt 标注和查看已有 mask，可以在基础工作流环境中启动：

```bash
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --refined-output-dir data/processed/segmentation/refined_masks_web \
  --host 127.0.0.1 \
  --port 7861
```

如果希望在 Web 页面中直接点击按钮运行 SAM2，需要同时提供 SAM2 官方环境和 checkpoint：

```bash
SAM2_CONDA_ENV=wound-sam2-official \
SAM2_CHECKPOINT=/home/fuchao/code/external/sam2/checkpoints/sam2.1_hiera_tiny.pt \
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --refined-output-dir data/processed/segmentation/refined_masks_web \
  --sam2-output-dir data/processed/segmentation/preannotations/sam2_prompted \
  --sam2-metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --sam2-results-json data/processed/segmentation/preannotations/sam2_prompted_web_results.json \
  --sam2-device cuda \
  --host 127.0.0.1 \
  --port 7861
```

也可以不用环境变量，直接传入：

```bash
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --refined-output-dir data/processed/segmentation/refined_masks_web \
  --sam2-conda-env wound-sam2-official \
  --sam2-checkpoint /home/fuchao/code/external/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --sam2-output-dir data/processed/segmentation/preannotations/sam2_prompted \
  --sam2-metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --sam2-results-json data/processed/segmentation/preannotations/sam2_prompted_web_results.json \
  --sam2-device cuda \
  --host 127.0.0.1 \
  --port 7861
```

建议使用 `manifest_sam2_prompted.csv` 作为交互式工作 manifest。页面触发 SAM2 后会把当前图片的 `sam2_mask_path` 写回该 manifest，方便后续继续查看、合并展示和人工精修。

本机浏览器打开首页：

```text
http://127.0.0.1:7861
```

页面结构：

- `/`：项目总览主页
- `/segmentation`：伤口分割标注流水线
- `/quantification`：AI-Enabled Wound Quantification Phase 1 页面

如果在服务器上运行，并希望从本地电脑访问，推荐使用 SSH 端口转发：

```bash
ssh -L 7861:127.0.0.1:7861 fuchao@SERVER_HOST
```

然后在本地浏览器打开：

```text
http://127.0.0.1:7861
```

## 标注操作

页面顶部按三步组织主要功能：

- 标题下方保留一句主流程说明，并提供 `展开流程说明` / `收起流程说明` 按钮。
- 展开后会显示 Step 1 到 Step 3 的详细拆解和 Box / 正点 / 负点图例。
- `Step 1 · 原图定位`、`Step 2 · 模型预标注`、`Step 3 · 人工精修` 三张卡片本身就是进入对应步骤的入口。
- 三张 Step 卡片中的长说明被折叠成 `!` 提示按钮；鼠标悬停时才显示解释，减少页面常驻小字。
- 点击 `Step 1 · 原图定位` 后，下方会展开 `标注工具`，用于选择 Box / 正点 / 负点、撤销点、清空本图、保存 prompt 和打开原图。
- 点击 `Step 2 · 模型预标注` 后，下方会展开 `预标注工具`，用于运行 SAM2、查看结果和打开当前 SAM2 mask。
- 点击 `Step 3 · 人工精修` 后，下方会展开 `精修工具`，主画布切换到 mask 修正模式，只显示原图与可编辑 mask，不再显示 Box、正点、负点，避免干扰修边界。
- 当前默认 mask 透明度为 `85%`，并放在 `公共工具` 中统一控制；在 Step 2 结果查看、Step 3 修正结果、三图对比和精修视图中同步应用，便于更清楚观察 mask 覆盖范围。
- `公共工具`：放置三个步骤都会用到的适配窗口、缩放、100% 显示、上一张、下一张，以及统一控制 Step 2 / Step 3 mask 显示强度的透明度滑杆。

标注模式包括：

- `Box`：拖拽矩形框，限定完整伤口位置。
- `正点`：点击确定属于伤口的位置。
- `负点`：点击确定不属于伤口的位置。

页面也提供多种展示模式：

- `标注展示`：只显示原图、box、正点、负点，适合继续修改 prompt。
- `预标注结果`：显示 SAM2 mask overlay，同时叠加当前标注信息，适合检查结果是否被 prompt 正确约束。
- `修正结果`：显示保存后的 Web 人工修正 refined mask，适合确认保存结果。
- `三图对比`：同时显示原图、SAM2 预标注、人工修正 refined mask，适合一眼比较预标注与人工修正差异，也方便截图发给协作者讨论下一步优化。

页面内触发 SAM2 的行为：

- 只运行当前图片，不会重新处理整个 manifest。
- 运行前会自动保存当前图的 prompt。
- 输出 mask 会写入 `--sam2-output-dir`。
- 推理元数据会写入 `--sam2-metadata-dir`。
- 当前 manifest 会更新该图片的 `sam2_mask_path`。
- 推理完成后页面自动切换到 `预标注结果` 视图。
- 如果效果不好，可以继续调整 Box / 正点 / 负点，再次点击 `运行 SAM2 预标注` 覆盖当前图的预标注结果。

页面入口已经合并到顶部三步流程中：

- `Step 1` 卡片只保留流程入口；进入标注后，Box / 正点 / 负点、撤销点、清空本图、保存 Prompt、打开原图会出现在下方 `标注工具` 中。
- `Step 2` 卡片点击后会切到预标注视图，并显示 `预标注工具`，其中包含运行 SAM2、查看预标注 overlay、打开当前 SAM2 二值 mask。
- `Step 3` 卡片点击后会切到精修视图，并显示 `精修工具`；其中包含补全空洞、添加区域、擦除区域、查看修正结果、三图对比、重载预标注、保存修正结果等操作。
- `公共工具` 中只保留跨步骤通用操作，避免和三步流程重复。
- 如果当前 manifest 没有 `sam2_mask_path`，`打开 SAM2 mask` 入口会禁用；可以先在页面运行 SAM2，或使用带结果路径的 manifest 启动。

如果需要展示预标注结果，启动 Web 工具时建议使用带 `sam2_mask_path` 的 manifest，例如：

```bash
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --refined-output-dir data/processed/segmentation/refined_masks_web \
  --host 127.0.0.1 \
  --port 7861
```

如果仍使用原始 `manifest.csv`，页面可以继续标注 prompt，但无法显示 SAM2 预标注 mask。

Box 标好后可以继续微调：

- 鼠标移动到 box 的边或角时，光标会变成调整形状。
- 拖拽左、右、上、下边可以调整宽度或高度。
- 拖拽四个角可以同时调整宽度和高度。
- 如果 box 偏差很大，也可以直接重新拖拽一个新的 box 覆盖旧 box。

推荐每张图至少标：

- 1 个紧框。
- 1 到 3 个正点。
- 2 到 5 个负点。

快捷键：

- `b`：切换到 Box。
- `p`：切换到 正点。
- `n`：切换到 负点。
- `f`：图片适配窗口。
- `+` / `-`：放大 / 缩小图片。
- `0`：恢复 100% 显示。
- `Ctrl` / `Cmd` + 鼠标滚轮：连续缩放图片。
- `Ctrl+S` / `Cmd+S`：保存当前图 prompt。
- 左右方向键：切换上一张 / 下一张。

页面默认会把图片缩放到标注区域内，方便一屏查看完整图像。需要检查边界或小伤口时，可以放大后在图像区域内滚动查看。

Step 3 精修快捷键：

- `a`：切换到添加区域。
- `e`：切换到擦除区域。
- `g`：切换到多边形。
- `Enter`：在多边形模式下，用当前多边形覆盖 mask。
- `Backspace`：在多边形模式下撤销最后一个顶点。
- 双击多边形顶点：删除该顶点。
- `Ctrl+S` / `Cmd+S`：精修模式下保存当前 refined mask。


## 预标注 Mask 人工修正

如果预标注结果已经基本覆盖伤口，但面积过大、边界偏移或漏掉局部区域，点击主页 `Step 3 · 人工精修` 中的 `进入精修`。

精修模式会直接复用主画布，只展示原图和当前 mask，不显示 Box、正点、负点等 prompt 信息，适合专注做预标注结果修正。缩放、适配窗口、上一张、下一张等公共工具继续保留在同一页面。

主页 Step 3 进入精修时，默认优先载入当前 SAM2 预标注 mask，确保 `查看结果` 和 `进入精修` 看到的是同一次预标注结果。

精修模式的默认 mask 载入优先级：

- SAM2 预标注 mask。
- MedSAM2 预标注 mask。
- manifest 中已有的 refined mask。
- 如果以上都不存在，则从空白 mask 开始。

如果已经保存过 Web 人工修正 mask，图像列表会显示 `已修正`；再次点击 `进入精修` 仍会先回到当前预标注结果，避免旧修正 mask 和新 SAM2 结果混用。

可用操作：

- `添加区域`：把漏掉的伤口区域画入 mask。
- `擦除区域`：去掉正常皮肤、尺子、手套、背景布等误分区域。
- `补全空洞`：自动填充伤口主体内部被包围的小空隙，适合处理本应连续、但中间有漏分孔洞的区域。
- 当前精修页默认突出 `补全空洞`、`添加区域`、`擦除区域` 三类高频操作；多边形相关功能已隐藏，以减少按钮干扰。
- `多边形`：当前多边形会从 SAM2 / MedSAM2 / refined mask 自动生成，代表当前 mask 的主轮廓。
- `多边形覆盖 Mask`：把当前多边形作为新的完整 mask，适合快速修正主体轮廓。
- `多边形擦除 Mask`：把多边形区域从 mask 中删除，适合快速去掉大片误分区域。
- `撤销顶点` / `从 Mask 重建多边形`：修正或恢复多边形控制点。
- `画笔` / `修正区域大小`：调整添加 / 擦除区域的屏幕显示大小。
- `透明度`：调整青绿色 mask overlay 的显示强度。
- `重载预标注`：放弃当前未保存修改，重新载入 SAM2 / MedSAM2 等预标注来源。
- `保存修正 Mask`：保存当前二值 mask，成功后图像列表会显示已修正状态，并可点击 `查看修正结果` 或 `三图对比` 回看。

多边形与 mask 同步规则：

- SAM2 / MedSAM2 预标注脚本会在 mask 旁边生成 `{image_id}.polygon.json`，用于保存可编辑的主伤口多边形。
- 页面载入预标注 mask 后，会优先读取对应的 polygon JSON；读取 polygon 只作为可编辑轮廓显示，不会改写原始 SAM2 mask。
- 如果没有 polygon JSON，页面才会从当前 mask 自动抽取一个主轮廓多边形；这个过程也不会改变 mask 本身。
- 使用 `添加区域` / `擦除区域` 修改 mask 后，页面会重新从最新 mask 同步多边形。
- 拖动多边形顶点或点击 `多边形覆盖 Mask` 后，mask 才会同步更新为该多边形覆盖的区域。
- 保存 Web 人工修正结果时，会同时保存 `{image_id}.png` 和 `{image_id}.polygon.json`。
- 如果多边形被改乱，可以点击 `从 Mask 重建多边形`，重新从当前 mask 抽取轮廓。

如果已经有旧的 SAM2 mask，不想重新跑模型，也可以直接从现有 mask 生成 polygon JSON：

```bash
scripts/perception/segmentation/generate_mask_polygons.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --mask-kind sam2 \
  --summary-json data/processed/segmentation/preannotations/sam2_prompted_polygon_summary.json \
  --overwrite
```

默认会把 polygon JSON 保存到 mask 同目录，例如：

```text
data/processed/segmentation/preannotations/sam2_prompted/08-02.polygon.json
```

polygon JSON 的基本格式如下：

```json
{
  "image_id": "08-02",
  "source": "preannotation_mask",
  "model_name": "sam2",
  "mask_path": "data/processed/segmentation/preannotations/sam2/08-02.png",
  "image_size": {"width": 1308, "height": 1676},
  "polygons": [
    {
      "label": "wound",
      "is_primary": true,
      "points": [[459.0, 654.0], [913.0, 654.0], [913.0, 887.0], [459.0, 887.0]],
      "bbox": [459, 654, 913, 887],
      "area_px": 12345
    }
  ]
}
```

这意味着后续也可以直接修改 JSON 中的 `points` 数据，再由 Web 页面或后续脚本把 polygon 反生成 mask。

多边形推荐操作流程：

- 先放大到伤口区域。
- 先观察自动生成的多边形是否覆盖当前 mask 主轮廓。
- 拖拽任意顶点微调边界。
- 如果漏点或点错了，用 `撤销顶点` 删除最后一个点。
- 确认后点击 `多边形覆盖 Mask`。
- 如果某片区域明显误分，用多边形圈住误分区域，再点击 `多边形擦除 Mask`。
- 最后用小画笔做局部修边，并保存修正 mask。

修正区域大小说明：

- 画笔 / 修正框大小按屏幕像素计算，不会随着图片放大而变粗。
- 放大图片后，同样的修正区域会对应更少的原图像素，因此更适合精细处理伤口边缘。
- 如果要大面积补 mask 或擦除误分，先调大 `修正区域大小`；如果要贴边修正，先放大图片，再调小修正区域。

保存位置由启动参数 `--refined-output-dir` 控制，默认是：

```text
data/processed/segmentation/refined_masks_web
```

保存后的文件名为：

```text
{image_id}.png
```

例如：

```text
data/processed/segmentation/refined_masks_web/08-02.png
```

修正页不会覆盖原始 SAM2 / MedSAM2 预标注结果，因此可以安全反复试验。后续如果要把这些结果作为正式 refined mask，建议再运行 mask 校验流程，确认尺寸一致、二值、非空，并按项目数据规范导入 manifest。

快捷键：

- `a`：添加区域。
- `e`：擦除区域。
- `g`：多边形。
- `Enter`：用当前多边形覆盖 mask。
- `Backspace`：撤销最后一个多边形顶点。
- `f`：图片适配窗口。
- `+` / `-`：放大 / 缩小图片。
- `0`：恢复 100% 显示。
- `Ctrl` / `Cmd` + 鼠标滚轮：连续缩放图片。
- `Ctrl+S` / `Cmd+S`：保存当前修正 mask。
- 左右方向键：切换上一张 / 下一张。

## Box 标注建议

Box 应该框住完整伤口，但不要大面积包含正常皮肤。

推荐：

- 边界比伤口外缘稍微多留一点空间。
- 对大面积创面，覆盖所有明显开放创面和坏死区域。
- 对小伤口，box 尽量贴近伤口，避免把尺子和背景一起框进去。

不推荐：

- box 覆盖整条腿或大块正常皮肤。
- box 包含大面积尺子、手套、敷料或背景布。
- 多个远距离独立伤口放在同一个 box 中。

## 正点标注建议

正点应放在最确定属于伤口的位置。

可选择：

- 红色肉芽组织。
- 黄色腐肉 / 渗出区域。
- 黑色坏死组织。
- 清楚的开放创面内部。
- 边界清晰的大伤口可放多个正点覆盖不同组织区域。

避免：

- 只点在模糊边缘。
- 点在正常皮肤发红区域。
- 点在尺子色块、文字或背景布上。

## 负点标注建议

负点用来告诉模型“不要扩到这里”。

优先点在：

- 正常皮肤。
- 尺子。
- 手套。
- 敷料。
- 背景布。
- 模型上次错误扩张的方向。

如果 mask 总是过大，应在扩张方向加负点。例如 mask 向右扩到正常皮肤，就在伤口右侧正常皮肤上放 1 到 2 个负点。

## 完整区域原则

当前阶段希望每次预标注得到“一块完整伤口区域”。因此：

- 一个主要伤口对应一个 box。
- 如果一个图中有多个独立伤口，优先标主伤口。
- 如果后续需要多伤口实例分割，应扩展 manifest 或 prompt 格式，而不是强行用一个 box 处理多个远距离伤口。

## 输出 JSON 格式

保存后的 prompt 文件示例：

```json
{
  "08-02": {
    "bounding_box": [210, 285, 345, 380],
    "points": [
      {"x": 260, "y": 330, "is_positive": true},
      {"x": 390, "y": 340, "is_positive": false},
      {"x": 245, "y": 420, "is_positive": false}
    ]
  }
}
```

字段说明：

- `bounding_box`：`[x1, y1, x2, y2]`，原图坐标。
- `x1, y1`：左上角。
- `x2, y2`：右下角。
- `is_positive: true`：正点。
- `is_positive: false`：负点。

## 用 Prompt 运行 SAM2

```bash
SAM2_CONDA_ENV=wound-sam2-official \
scripts/perception/segmentation/run_sam2.sh \
  --manifest data/processed/segmentation/manifest.csv \
  --output-manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --output-dir data/processed/segmentation/preannotations/sam2_prompted \
  --metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --results-json data/processed/segmentation/preannotations/sam2_prompted_results.json \
  --device cuda \
  --checkpoint /home/fuchao/code/external/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --overwrite
```

## 生成 Review Panel

```bash
scripts/perception/segmentation/visualize_review.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --output-dir data/processed/segmentation/review_panels_sam2_prompted \
  --sam2-metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json
```

Review panel 会显示：

- box。
- 正点。
- 负点。
- SAM2 实际使用的 effective prompt。
- 自动 ROI / crop 信息。

## 与精修 Mask 的关系

Prompt 标注只用于提高自动预标注质量，不等同于最终真值。

最终训练 nnU-Net 前，仍需要：

- 人工精修 mask。
- 导入 refined mask。
- 校验 mask 是否二值、非空、尺寸一致。
- 形成高质量 ground truth 数据集。
