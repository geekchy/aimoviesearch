# AI 真人剧参考检索与改写引擎

本项目是一个本地优先的影视参考检索 MVP。它接收剧本片段、题材、场景描述或镜头需求，解析成结构化检索条件后，从本地视频素材库中切分镜头、抽取关键帧、建立向量索引，并返回最相关的参考镜头结果。选中的参考图可进一步发送到 Banana API 做图像编辑。

## 系统架构

```mermaid
flowchart TD
    A["用户输入剧本/场景"] --> B["Query Parser"]
    B --> C["OpenCLIP 文本向量"]
    C --> D["FAISS / NumPy 向量检索"]
    D --> E["候选关键帧 Top-N"]
    E --> F["Qwen / Heuristic Rerank"]
    F --> G["Top-K 参考结果"]
    G --> H["Banana API 编辑接口"]
```

目录结构如下：

```text
app/
  api/        FastAPI 路由
  core/       配置、日志、异常
  db/         SQLAlchemy 模型与会话
  schemas/    Pydantic v2 请求/响应
  services/   入库、镜头切分、embedding、检索、重排
  tasks/      背景任务与 job 状态
  utils/      FFmpeg、文件、图片工具
data/
  raw_videos/         原始视频
  normalized_videos/  标准化视频
  split_clips/        镜头切片
  keyframes/          关键帧
  thumbnails/         缩略图
  indexes/            向量索引与缓存
scripts/
  ingest_video.py
  rebuild_index.py
  backfill_vlm_tags.py
tests/
```

## 当前 MVP 能力

已实现：

- 本地视频导入接口和后台任务
- PySceneDetect 包装与单镜头降级方案
- 每个镜头关键帧抽取
- OpenCLIP 兼容 embedding 服务，缺依赖时自动降级为 deterministic mock embedding
- 本地向量索引与 Top-K 检索
- 中文 query parser
- 候选结果二次重排接口
- Banana API 客户端预留
- SQLite 元数据存储
- pytest 单元测试和基础集成测试

暂未做：

- 真正的视频生成
- 多镜头连续性控制
- 复杂工作台前端
- 生产级任务队列分布式部署

## 安装步骤

1. 创建 Python 3.11 虚拟环境。
2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 复制环境变量文件：

```bash
cp .env.example .env
```

4. 按需修改 `.env` 中的数据目录、数据库、模型地址、Banana 配置。

## FFmpeg 安装

Windows：

1. 从 FFmpeg 官方发行页或可信镜像下载二进制。
2. 将 `ffmpeg.exe` 和 `ffprobe.exe` 加入系统 `PATH`。
3. 终端执行 `ffmpeg -version` 与 `ffprobe -version` 验证。

macOS：

```bash
brew install ffmpeg
```

Ubuntu / Debian：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

## PySceneDetect 依赖说明

项目通过 `scenedetect` 做镜头边界检测，默认支持：

- `detect-content`
- `detect-adaptive`

同时需要 `opencv-python` 才能正常导入 `scenedetect`。

如果环境里没有 PySceneDetect，系统会自动退化为“整段视频视为一个镜头”，方便先跑通开发流程，但检索质量会下降。

## 本地模型准备

### OpenCLIP

当前 `requirements.txt` 已包含 `open-clip-torch`、`torch` 与 `faiss-cpu`。第一次真正加载 OpenCLIP 时，会从 Hugging Face 拉取对应权重到本地缓存目录。

默认缓存路径通常在：

```text
C:\Users\<你的用户名>\.cache\huggingface\
```

### Qwen / 兼容 VLM

MVP 默认 `USE_REMOTE_VLM_RERANK=false`，会使用启发式重排保证接口可运行。

如果你有本地 OpenAI 兼容的 Qwen VL 服务，可设置：

```env
USE_REMOTE_VLM_RERANK=true
QWEN_BASE_URL=http://127.0.0.1:8001
QWEN_MODEL=Qwen2.5-VL-7B-Instruct
```

## `.env` 关键配置说明

- `DATA_ROOT`: 数据根目录
- `DATABASE_URL`: SQLite 或 PostgreSQL 连接串
- `USE_FAISS`: 安装 FAISS 后可切换为 `true`
- `OPENCLIP_MODEL` / `OPENCLIP_PRETRAINED`: embedding 模型
- `QWEN_BASE_URL` / `QWEN_MODEL`: 本地 VLM 服务
- `BANANA_API_KEY` / `BANANA_BASE_URL`: Banana 编辑接口
- `SPLIT_CLIPS_ENABLED`: 是否默认导出镜头片段

## 启动方式

启动 API：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

运行测试：

```bash
pytest
```

## 如何导入视频

### API

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/video \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "data/raw_videos/got_s01e01.mp4",
    "title": "Example Show S01E01",
    "genre_tags": ["medieval", "political", "fantasy"]
  }'
```

### 脚本

```bash
python scripts/ingest_video.py data/raw_videos/got_s01e01.mp4 --title "Example Show S01E01" --genre-tag medieval --genre-tag political
```

入库完成后会生成：

- `videos` / `shots` / `frames` 等数据库记录
- `data/normalized_videos/` 标准化视频
- `data/keyframes/` 关键帧
- `data/thumbnails/` 缩略图
- `data/indexes/` 向量索引与缓存

## 如何执行搜索

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位",
    "top_k": 10,
    "use_rerank": true
  }'
```

示例返回：

```json
{
  "query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位",
  "parsed_query": {
    "raw_query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位",
    "normalized_query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位",
    "genre": "medieval political drama",
    "scene_type": "interrogation hall",
    "lighting": "warm torchlight",
    "time_period": "medieval",
    "mood": ["oppressive"],
    "camera": ["medium shot", "low angle"],
    "props": ["torch"]
  },
  "results": [
    {
      "frame_id": 1,
      "video_id": 1,
      "video_title": "Example Show",
      "shot_id": 9,
      "timestamp_seconds": 123.4,
      "image_path": "data/keyframes/example/shot_00009/frame_00_00123400.jpg",
      "thumbnail_path": "data/thumbnails/example/shot_00009/frame_00_00123400.jpg",
      "vector_score": 0.83,
      "rerank_score": 0.92,
      "scene_summary": "stone medieval hall with torch-lit walls",
      "camera_guess": "medium shot",
      "mood_guess": ["tense", "dark"],
      "props": ["torch", "stone wall"],
      "explanation": "matched 4 structured attributes"
    }
  ]
}
```

## 如何接 Banana API

如果 Banana API 已配置：

```env
BANANA_API_KEY=your_api_key
BANANA_BASE_URL=https://your-banana-endpoint
```

调用：

```bash
curl -X POST http://127.0.0.1:8000/api/banana/edit \
  -H "Content-Type: application/json" \
  -d '{
    "reference_image_path": "data/keyframes/shot_001/frame_mid.jpg",
    "edit_prompt": "replace throne with interrogation chair, keep stone hall and torch lighting",
    "mask_path": null
  }'
```

未配置 Banana 时，接口会返回 mock 响应，便于前后链路联调。

## 常用脚本

- `python scripts/rebuild_index.py`
  重新读取所有关键帧并构建向量索引
- `python scripts/backfill_vlm_tags.py`
  用启发式结果回填空缺的标签记录

## 常见错误排查

### 1. `FFMPEG_NOT_AVAILABLE`

- 确认 `ffmpeg` 和 `ffprobe` 已安装并在 `PATH` 中
- 检查 `.env` 中 `FFMPEG_BINARY` / `FFPROBE_BINARY` 是否正确

### 2. `VIDEO_NOT_FOUND`

- 检查传入路径是否相对当前工作目录
- 优先使用项目内 `data/raw_videos/...` 路径

### 3. 搜索结果为空

- 确认至少完成一次入库
- 确认 `data/indexes/` 已生成索引文件
- 运行 `python scripts/rebuild_index.py` 重建索引

### 4. Qwen 重排没有生效

- 检查 `USE_REMOTE_VLM_RERANK=true`
- 检查 `QWEN_BASE_URL` 是否为 OpenAI 兼容服务
- 查看 `data/logs/app.log` 中的请求失败日志

### 5. Banana 返回 mock

- 说明 `BANANA_API_KEY` 或 `BANANA_BASE_URL` 尚未配置

## 后续扩展建议

- 将当前 `BackgroundTasks` 替换为 Celery 或 RQ
- 将 NumPy/FAISS 索引切换为 Milvus
- 为全量 FrameTag 生成独立批处理任务
- 增加一个 Gradio/Jinja 检索工作台
