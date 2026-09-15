# PDF 解析能力实测报告

> 由 `scripts/verify_pdf_backends.py` 自动生成。测试文件由脚本用 PyMuPDF 现场生成，
> 内容包含中文正文、英文公式、表格、双栏排版、图片型扫描件等真实场景。

## 一、三后端总览

| 文件 | 场景 | pymupdf | pdfplumber | pypdf |
| --- | --- | --- | --- | --- |
| `01_chinese.pdf` | 纯中文文本（2 页） | ✓ 7.2ms / 626字符 | ✓ 321.7ms / 614字符 | ✓ 213.7ms / 1150字符 |
| `02_mixed_en.pdf` | 纯英文 + 公式（2 页） | ✓ 2.7ms / 712字符 | ✓ 18.9ms / 705字符 | ✓ 4.1ms / 705字符 |
| `03_table.pdf` | 空格对齐伪表格（1 页） | ✓ 2.3ms / 212字符 | ✓ 9.9ms / 211字符 | ✓ 2.0ms / 211字符 |
| `04_two_column.pdf` | 双栏排版（1 页） | ✓ 2.3ms / 617字符 | ✓ 19.7ms / 612字符 | ✓ 5.9ms / 1134字符 |
| `05_multipage.pdf` | 多页（8 页） | ✓ 2.9ms / 414字符 | ✓ 22.2ms / 409字符 | ✓ 7.2ms / 668字符 |
| `06_long.pdf` | 多页长文（6 页） | ✓ 3.6ms / 985字符 | ✓ 55.3ms / 967字符 | ✓ 9.2ms / 1796字符 |
| `07_scanned.pdf` | 图片型（英文，需 OCR） | ✗ 失败 | ✗ 失败 | ✗ 失败 |
| `08_crosspage_table.pdf` | 跨页表格（2 页） | ✓ 3.0ms / 1301字符 | ✓ 46.0ms / 1301字符 | ✓ 8.1ms / 1301字符 |
| `10_ruled_table.pdf` | 带边框表格 | ✓ 3.1ms / 139字符 | ✓ 11.0ms / 242字符 | ✓ 2.9ms / 135字符 |
| `11_booktabs_table.pdf` | 三线表 | ✓ 2.9ms / 180字符 | ✓ 10.5ms / 174字符 | ✓ 3.1ms / 174字符 |
| `09_no_text_layer.pdf` | 无文本层 | ✗ 失败 | ✗ 失败 | ✗ 失败 |
| `12_chinese_scanned.pdf` | 图片型（中文，需 OCR） | ✗ 失败 | ✗ 失败 | ✗ 失败 |

## 二、中文保真度（决定后端选型的关键指标）

| 文件 | pymupdf 中文字符 | pdfplumber 中文字符 | pypdf 中文字符 |
| --- | --- | --- | --- |
| `01_chinese.pdf` | 414 | 414 | **52** ⚠️ |
| `04_two_column.pdf` | 414 | 414 | **54** ⚠️ |
| `05_multipage.pdf` | 207 | 207 | **36** ⚠️ |
| `06_long.pdf` | 621 | 621 | **53** ⚠️ |
| `10_ruled_table.pdf` | 0 | 2 | 0 |

## 三、速度对比（同一文件的解析耗时，毫秒）

| 文件 | pymupdf | pdfplumber | pypdf |
| --- | --- | --- | --- |
| `01_chinese.pdf` | 2.4 | 22.9 | 5.6 |
| `02_mixed_en.pdf` | 2.9 | 17.8 | 3.6 |
| `03_table.pdf` | 2.4 | 9.3 | 1.8 |
| `04_two_column.pdf` | 2.3 | 19.3 | 5.7 |
| `05_multipage.pdf` | 2.7 | 15.7 | 5.0 |
| `06_long.pdf` | 2.9 | 57.2 | 8.0 |
| `07_scanned.pdf` | 失败 | 失败 | 失败 |
| `08_crosspage_table.pdf` | 2.9 | 45.6 | 6.8 |
| `10_ruled_table.pdf` | 2.9 | 9.6 | 2.7 |
| `11_booktabs_table.pdf` | 2.8 | 9.5 | 3.6 |
| `09_no_text_layer.pdf` | 失败 | 失败 | 失败 |
| `12_chinese_scanned.pdf` | 失败 | 失败 | 失败 |

## 四、结构化能力

| 能力 | pymupdf | pdfplumber | pypdf |
| --- | --- | --- | --- |
| 按块提取（保留段落结构） | ✅ `get_text("blocks")` | ✅ 自动 | ❌ 仅纯文本 |
| 双栏排版按列排序 | ✅ 已实现 | ❌ 左右栏交错 | ❌ 左右栏交错 |
| 表格结构提取 | ❌ | ✅ `extract_tables()` | ❌ |
| 需要边框才识别表格 | — | ⚠️ 是 | — |
| 中文 CID 字体解码 | ✅ | ✅ | ❌ 乱码 |
| 速度 | 最快 | 最慢 | 中等 |

## 五、支持的文件格式

| 格式 | 扩展名 | 状态 | 说明 |
| --- | --- | --- | --- |
| PDF | `.pdf` | ✅ 三后端可选 | 文本型可用；扫描件需 OCR（见第六节） |
| Word | `.docx` | ✅ | python-docx，含表格提取 |
| Word 旧版 | `.doc` | ❌ 明确拒绝 | 提示「请先另存为 .docx」 |
| Markdown | `.md` `.markdown` | ✅ | 按纯文本读入（标记由后续切分处理） |
| 纯文本 | `.txt` `.text` | ✅ | 自动尝试 utf-8/utf-8-sig/gb18030/gbk/latin-1 |
| 其他 | 任意 | ❌ 明确拒绝 | 返回「不支持的文件类型」而非崩溃 |

注册的扩展名集合：`['.doc', '.docx', '.markdown', '.md', '.pdf', '.text', '.txt']`
