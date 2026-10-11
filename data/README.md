# data/ · 语料与运行产物

| 子目录 | 内容 | 是否随仓库提交 |
| --- | --- | --- |
| `raw/` | 15 篇 CNKI 期刊论文 PDF（评测语料）+ `MANIFEST.md`（文件名/大小/SHA256） | **不入库**（第三方版权材料，见 `.gitignore`），随交付包提供 |
| `vectorstore/` | 语料索引：`index.faiss` / `vectors.npy` / `chunks.json` / `documents.json` / `meta.json` | **不入库**（可重建），随交付包提供 |
| `processed/` | 切分中间产物 | 不入库（由切分重建） |
| `cache/` | 语义缓存、模型权重缓存 | 不入库 |
| `logs/` | RAG 请求日志、Agent 轨迹 | 不入库 |

## 为什么要放两份（入库 vs 交付）

语料 PDF 属于教材章节 / 他人论文，放进公开仓库有版权风险，因此 `.gitignore`
只排除 **PDF 与运行产物**，而把"语料清单 + SHA256 指纹"（`raw/MANIFEST.md`）
与索引一并提供，既保证可校验同一性，又保证 clone 下来就能直接起服务。

## 重建索引

```bash
# 在仓库根执行；语料放 data/raw/ 后：
python scripts/build_index.py --rebuild
```
