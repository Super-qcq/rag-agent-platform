# -*- coding: utf-8 -*-
"""
================================================================
rag_engine.py —— RAG 检索增强生成核心引擎
================================================================
【项目背景】知识问答平台 RAG 引擎
【技术要点】严格遵循笔记「(重点)基于Milvus 智能回复」的完整代码范式，
           并按「加载 → 切割 → 向量化 → 向量存储 → 检索」五段式组织，
           同时做了企业级扩展：多格式加载 + 中文递归分割 + 分数阈值防幻觉
           + Milvus 原生 filter 元数据过滤。

【流程总览】
    ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
    │ 文档加载 │→│ 文本切割 │→│ 向量化  │→│ Milvus │→│ 混合检索 │
    │多格式   │  │中文递归 │  │Embed   │  │COSINE │  │阈值/过滤│
    └────────┘  └────────┘  └────────┘  └────────┘  └────────┘
================================================================
"""

from __future__ import annotations

import csv
import json
import os
import re
from typing import Any, Iterable, Optional

from dotenv import load_dotenv
from langchain.embeddings import init_embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient

# 项目配置中心（所有环境变量统一从 .env 读取，不写死）
from app import config

load_dotenv(override=True)

# =================================================================
# 一、文档加载器注册表（多格式支持）
#    用「扩展名 → 加载方式」的字典管理，新增格式只需在此注册，
#    体现了「开闭原则」：对扩展开放、对修改关闭。
# =================================================================


class KnowledgeLoader:
    """多格式知识库文件加载器：把任意后缀的文档统一转成 Document 列表。"""

    # 各格式的加载函数：入参为文件绝对路径，返回 Document 列表
    LOADERS = {
        # --- 纯文本：走 TextLoader（最通用） ---
        ".txt": "text",
        # --- Markdown：UnstructuredMarkdownLoader 结构化解析（笔记写法） ---
        #    能解析 md 结构（标题/列表/表格）后输出干净文本，供后续中文递归切割
        ".md": "md",
        ".markdown": "md",
        # --- PDF：PyPDFLoader 逐页加载，每页一个 Document ---
        ".pdf": "pdf",
        # --- CSV：每行一条记录，同时把列名带进内容，便于检索时定位 ---
        ".csv": "csv",
        # --- JSON / JSONL：整文件为一个 Document（企业配置、结构化数据） ---
        ".json": "json",
        ".jsonl": "jsonl",
        # --- HTML：剥掉标签取正文 ---
        ".html": "html",
        ".htm": "html",
        # --- Word：python-docx 提取段落文本 ---
        ".docx": "docx",
        ".doc": "docx",
    }

    @staticmethod
    def _load_text(path: str) -> list[Document]:
        """
        txt 加载：自动尝试 utf-8，失败回退 gbk（兼容老文件）。
        TXT 文本加载器（生产级容错封装）

        为什么不直接用原生的 TextLoader？这里有 2 个核心好处：
        1. 编码自动回退（防报错）：
           按 UTF-8 -> GBK -> UTF-8-SIG 顺序依次尝试解码，即便遇到 Windows 老旧文件
           或未知乱码字符，最后也有 errors="ignore" 兜底，绝不会让服务抛异常崩溃。
        2. 来源字段统一（好对齐）：
           直接把文件路径锁定写入 metadata["source"]，统一规范字段名，
           后续切块后可直接解包写入 Milvus 数据库的 source 列。

        """

        from langchain_community.document_loaders import TextLoader

        # ============================================================
        # 官方 TextLoader 改造（对应笔记「27.2.2 加载TXT」）
        # ============================================================
        # 笔记写法：
        #   from langchain.document_loaders import TextLoader
        #   text_loader = TextLoader('./test.txt')
        #   docs = text_loader.load()   # 返回 List[Document]
        # 官方 TextLoader 默认按 UTF-8 读取，无法自动兼容 GBK 老文件，
        # 因此保留上面的"编码探测"逻辑（UTF-8 -> GBK -> UTF-8-SIG，
        # 最后 errors='ignore' 兜底），探测出编码后把文件交给官方
        # TextLoader 加载——既用上框架 Loader，又保住容错。
        enc = "utf-8"
        enc_ok = False
        for enc_candidate in ("utf-8", "gbk", "utf-8-sig"):
            try:
                with open(path, encoding=enc_candidate) as f:
                    f.read()
                enc = enc_candidate
                enc_ok = True
                break
            except UnicodeDecodeError:
                continue
        if not enc_ok:
            # 全部编码都失败 -> 兜底：忽略非法字节硬读（绝不崩溃）
            raw = open(path, encoding="utf-8", errors="ignore").read()
            return [Document(page_content=raw, metadata={"source": path})]

        loader = TextLoader(path, encoding=enc)
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = path  # 统一来源为绝对路径（对齐 Milvus source 列）
        return docs

    @staticmethod
    def _load_md(path: str) -> list[Document]:
        """Markdown 加载：用 UnstructuredMarkdownLoader（对应笔记写法）。

        说明：
          - langchain_community 的 UnstructuredMarkdownLoader 能结构化解析
            Markdown（标题/列表/表格），输出干净文本，供后续中文递归切割；
          - 底层依赖 unstructured 已在 langchain1.2 环境安装，无需额外装包；
          - mode="single"：整篇为一个 Document（与 txt 一致，切割交给 Splitter）。
        """

        from langchain_community.document_loaders import UnstructuredMarkdownLoader

        # 笔记「加载Markdown」写法：mode 可选 single/elements，strategy 可选 fast/hi_res
        #   - mode="single"    ：整篇为一个 Document（切块交给 Splitter）
        #   - strategy="fast"  ：快速解析（不做复杂版面分析），够用且快
        loader = UnstructuredMarkdownLoader(path, mode="single", strategy="fast")
        docs = loader.load()
        # 统一 metadata.source 为文件绝对路径（loader 可能返回相对名）
        for d in docs:
            d.metadata["source"] = path
        return docs

    @staticmethod
    def _load_pdf(path: str) -> list[Document]:
        """PDF 加载：逐页提取，页数进入 metadata 便于溯源。"""
        from langchain_community.document_loaders import PyPDFLoader
        # 参数说明与提取模式（extraction_mode）：
        # ● plain（默认值）：纯文本提取模式，直接提取文本流。
        # ● layout（布局感知提取模式）：
        #   ○ 机制：通过插入大量的空格、换行符来模拟原文中的多栏、缩进以及间距。
        #   ○ 适用场景：多栏排版的学术论文（如 arXiv 论文）、多栏报刊杂志、带有左右分栏排版的合同等。
        loader = PyPDFLoader(path)
        return loader.load()

    @staticmethod
    def _load_csv(path: str) -> list[Document]:
        """CSV 加载：表头拼接成自然语言句子，提升语义可检索性。"""

        # ============================================================
        # 官方 CSVLoader 改造（对应笔记「27.2.3 加载CSV」）
        # ============================================================
        # 笔记写法：
        #   from langchain_community.document_loaders.csv_loader import CSVLoader
        #   loader = CSVLoader(file_path=..., source_column='author')
        #   data = loader.load()   # 每行一条 Document
        # 官方默认行为与原手写版等价：
        #   - 每行一个 Document；page_content = "列名: 值" 多行拼接
        #     （手写版用中文"："+逗号，官方用英文": "换行，对语义检索无实质影响）；
        #   - metadata 自带 source(文件路径) 与 row(行号)。
        # 若想让某一列作为溯源字段（如"学号"），可加参数 source_column="列名"。
        from langchain_community.document_loaders import CSVLoader

        # 【关键修复】必须显式指定 UTF-8 编码。
        # 背景：后端在 Windows 以普通方式启动（无 -X utf8），open() 默认走本机
        # 代码页(cp936)；而常见 CSV/Excel 导出是 UTF-8(可能带 BOM)，不指定编码会抛
        #   RuntimeError: Error loading xxx.csv
        # 导致该文件"索引失败"。utf-8-sig 既能正确解码，又会自动剥离开头的 BOM。
        loader = CSVLoader(file_path=path, encoding="utf-8-sig")
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = path  # 统一来源为绝对路径
        return docs

    @staticmethod
    def _load_json(path: str) -> list[Document]:
        """JSON 加载：整文件序列化后作为一个 Document（结构紧凑）。"""

        # ============================================================
        # 官方 JSONLoader 改造（对应笔记「27.2.4 (重点)加载JSON」）
        # ============================================================
        # JSON 是笔记标注的重点格式，官方 JSONLoader 用 jq 语法解析：
        #   from langchain_community.document_loaders import JSONLoader
        #   loader = JSONLoader(file_path=..., jq_schema=".", text_content=False)
        #   - jq_schema="."       ：直接提取整个 JSON 对象（含所有字段）
        #                           （对应笔记 27.2.4.1 举例1 的用法）；
        #   - text_content=False  ：允许提取结果是非字符串(dict/list)，
        #                           Loader 自动序列化成 JSON 字符串作为 page_content；
        #   - 更精细场景（笔记 27.2.4.2 / 27.2.4.3）：
        #        jq_schema=".data.items[]" 逐条提取节点 + content_key 指定正文字段
        #        + is_content_key_jq_parsable=True 用 jq 语法解析 content_key
        #        + metadata_func 把同级字段(id/title/author...)写入 metadata。
        # 注意：JSONLoader 依赖 jq 库（环境已安装 jq 1.12.0，pip install jq）。
        from langchain_community.document_loaders import JSONLoader

        loader = JSONLoader(file_path=path, jq_schema=".", text_content=False)
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = path  # 统一来源为绝对路径
        return docs

    @staticmethod
    def _load_jsonl(path: str) -> list[Document]:
        """JSONL 加载：每行一条 JSON，拆成多个 Document 便于细粒度检索。"""

        # 说明：JSONLoader 面向单个 .json 文件（jq 解析整棵 JSON 树）；
        # JSONL（每行一条 JSON）官方没有开箱即用的 Loader，故保留手写实现：
        # 每行拆成一个 Document，便于细粒度检索。
        docs: list[Document] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    docs.append(
                        Document(
                            page_content=json.dumps(obj, ensure_ascii=False),
                            metadata={"source": path},
                        )
                    )
        return docs

    @staticmethod
    def _load_html(path: str) -> list[Document]:
        """HTML 加载：用 BeautifulSoup 抽取正文文本，去掉脚本与样式。"""

        # ============================================================
        # 官方 UnstructuredHTMLLoader 改造（对应笔记「加载HTML(了解)」）
        # ============================================================
        # 笔记写法：
        #   from langchain.document_loaders import UnstructuredHTMLLoader
        #   html_loader = UnstructuredHTMLLoader(
        #       file_path="...", mode="elements", strategy="fast")
        #   docs = html_loader.load()
        # 参数说明：
        #   - mode    ：single(整篇一个 Document) / elements(按标题、段落、
        #               列表、表格等语义元素拆成多个小文档)
        #   - strategy："fast"(快速，可能丢部分结构) / "hi_res"(精准，慢)
        # 本项目沿用"切块交给 Splitter"的统一设计，故 mode="single"；
        # strategy 用 "fast"（与笔记示例一致，够用且快）。
        from langchain_community.document_loaders import UnstructuredHTMLLoader

        loader = UnstructuredHTMLLoader(path, mode="single", strategy="fast")
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = path  # 统一来源为绝对路径
        return docs

    @staticmethod
    def _load_docx(path: str) -> list[Document]:
        """Word 加载：python-docx 提取段落与表格文本。"""

        # ============================================================
        # 官方 UnstructuredWordDocumentLoader 改造（对应笔记「加载word」）
        # ============================================================
        # 笔记写法：
        #   from langchain_community.document_loaders import UnstructuredWordDocumentLoader
        #   loader = UnstructuredWordDocumentLoader(
        #       file_path="...", mode="single")   # single: 返回单个 Document
        #   docs = loader.load()
        # 相比手写 python-docx，官方 Loader 能自动解析段落、表格、页眉页脚等
        # 复杂结构，且与项目其它 Loader 接口完全统一（load() 返回 Document 列表）。
        from langchain_community.document_loaders import UnstructuredWordDocumentLoader

        loader = UnstructuredWordDocumentLoader(path, mode="single")
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = path  # 统一来源为绝对路径
        return docs

    @classmethod
    def load(cls, path: str) -> list[Document]:
        """对外入口：根据文件后缀分派到对应加载器。"""
        # 提取文件扩展名并转小写规范化
        ext = os.path.splitext(path)[1].lower()
        # 查表匹配对应的加载器类型。
        handler = cls.LOADERS.get(ext)
        if handler is None:
            # 未知格式回退纯文本读取 调用通用的纯文本读取方法 _load_text 解析该文件并立即返回结果。
            return cls._load_text(path)
        #  作用：利用反射动态调用对应的解析方法。

        # 含义：

        # f"_load_{handler}" 动态拼出具体的方法名（例如 handler 为 "pdf" 时拼成 "_load_pdf"）。

        # getattr(cls, ...) 在当前类中动态获取该方法对象。

        # 加上 (path) 传入路径执行该方法，并返回其解析生成的 list[Document]。
        return getattr(cls, f"_load_{handler}")(path)


# =================================================================
# 二、RAG 引擎主体
# =================================================================
class RAGEngine:
    """
    平台知识库的检索增强生成引擎。

    职责：
      1. index_files()    —— 加载→切割→向量化→写入 Milvus（建索引）
      2. search()         —— 混合检索（向量 + 分数阈值 + 元数据 filter）
      3. build_context()  —— 把检索命中组装成带溯源的可读上下文
      4. stats() / list_files() —— 知识库健康状态（供前端监控台）
    """

    def __init__(
        self,
        milvus_uri: str = config.MILVUS_URI,
        db_name: str = config.MILVUS_DB_NAME,
        collection_name: str = config.MILVUS_COLLECTION_DEFAULT,
        embed_dim: int = config.EMBED_DIM,
    ) -> None:
        """初始化嵌入模型与 Milvus 连接（建库建集合）。

        参考笔记「(重点)基于Milvus 前置代码」：
          - MilvusClient(uri) → create_database → use_database → create_collection
          - 集合维度必须与嵌入模型输出维度严格一致（text-embedding-v3 → 1024）
          - 度量用 COSINE（余弦相似度，越大越相关）
        """
        self.collection_name = collection_name
        self.db_name = db_name
        self.embed_dim = embed_dim

        # ---- 1. 初始化 Embedding 模型（DashScope text-embedding-v3）
        # 参考 test.py 智能回复代码：provider="openai" 表示兼容 OpenAI 协议，
        # check_embedding_ctx_length=False 关键：关闭 tiktoken 预编码（笔记踩坑点）
        self.embed_model = init_embeddings(
            model=config.EMBED_MODEL,
            provider=config.EMBED_MODEL_PROVIDER,
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            check_embedding_ctx_length=False,
        )

        # ---- 2. 连接 Milvus 并确保数据库 / 集合存在
        # 若 Milvus 未启动（Docker Desktop 未开 / 服务异常），此处会抛连接异常，
        # 用中文明确提示排查方向，避免"裸报错"。
        try:
            self.client = MilvusClient(milvus_uri)
            self.client.list_databases()  # 触发一次真实连接，校验可用性
        except Exception as e:
            raise RuntimeError(
                f"[Milvus 连接失败] {milvus_uri} 不可达，请先启动 Milvus 服务"
                f"（Windows 下打开 Docker Desktop 并运行 milvus 容器）。原始错误：{e}"
            ) from e
        if self.db_name not in self.client.list_databases():
            self.client.create_database(db_name=self.db_name)
        self.client.use_database(db_name=self.db_name)
        if not self.client.has_collection(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=self.embed_dim,
                metric_type=config.MILVUS_METRIC_TYPE,  # "COSINE"
            )

    # ==================== 切割器（工厂方法） ====================
    def _build_splitter(self) -> RecursiveCharacterTextSplitter:
        """
        构建「中文专用」递归字符切割器。

        设计要点（笔记重点）：
          1. separators 按中文自然停顿降级：段落→句→句末标点→顿号→词
             相比默认英文分隔符，能避免把一句话拦腰截断；
          2. chunk_size / chunk_overlap：块大小与重叠长度（可 .env 调参）；
          3. add_start_index=True：记录每个块在原文档中的起始偏移，
             用于「溯源」——回答时可回到原文定位，防幻觉；
          4. keep_separator=True：保留句尾标点，避免丢句子的语气与逻辑。
        """
        return RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,  # 200
            chunk_overlap=config.CHUNK_OVERLAP,  # 30
            length_function=len,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "；", "……", "，", " ", ""],
            keep_separator=True,
        )

    # ==================== 建索引：加载→切割→向量化→入库 ====================
    def index_files(self, paths: Iterable[str]) -> dict[str, Any]:
        """
        把一个或多个文件写入 Milvus（增量建索引）。

        五段式流程：
          加载(多格式) → 切割(中文递归) → 向量化(embed_documents)
          → 存储(upsert) → 落盘(flush 强制持久化)
        """
        inserted = 0 # 计数器，记录最终成功存入 Milvus 的切片总条数。
        failed: list[str] = [] # 异常收集列表，用来存放处理失败的文件名和报错原因。
        indexed_sources: set[str] = set() # 记录已成功索引的文件名，用于更新 stats 缓存
        splitter = self._build_splitter() # 初始化中文递归切分器对象（复用配置，不需要每次循环都重复创建）。

        for path in paths:
            if not os.path.exists(path): 
                failed.append(path)
                continue
            try:
                # ---- 阶段0：幂等 —— 同一文件若已入库，先删其旧向量再写入 ----
                # 【数据一致性】直接 upsert 会因 id 分配不当导致重复数据；
                # 改为"按 source 先删后插"，保证任何时刻每个文件只有一份向量，
                # 重复执行建索引 / 重启自动建索引都不会产生脏数据。
                safe_src = os.path.basename(path) # 提取文件名（去掉前缀路径，例如 ./load/test.txt 变成 test.txt）。
                try:
                    #先删旧数据（幂等性保证）：

# 如果 test.txt 昨天传过一次，今天修改后重新上传；或者程序重启时自动扫目录；

# 如果直接写入，数据库里就会出现“昨天的旧版本”和“今天的新版本”两份数据，不仅浪费存储，检索时还会出现重复甚至过期的错误信息。

# 因此在入库前，先执行 self.client.delete(filter='source == "test.txt"')，把 Milvus 中该文件的老切片全部清空，确保任何文件在库里永远只有一份最新版本。
                    self.client.delete(
                        collection_name=self.collection_name,
                        filter=f'source == "{safe_src.replace(chr(34), "")}"',
                    )
                    self.client.flush(collection_name=self.collection_name)
                except Exception:
                    pass  # 首次入库无旧数据，删除空结果不视为错误

                # ---- 阶段1：加载（多格式支持） ----
                docs = KnowledgeLoader.load(path)
                # ---- 阶段2：切割（中文递归分割 + 溯源偏移） ----
                chunks = splitter.split_documents(docs)
                if not chunks:
                    continue
                # ---- 阶段3：向量化（批量，注意 DashScope 单次上限 10 条） ----
                # 企业级知识库 chunk 数量往往很大，必须分批调用 embedding 接口，
                # 否则会触发 "batch size should not be larger than 10" 错误。
                EMBED_BATCH = 10
                vectors: list[list[float]] = []
                texts = [c.page_content for c in chunks]
#                 为什么不直接传全部文本？

# 如果一份长文档切出了 100 个切片，直接调用 embed_documents(texts)，底层会把 100 条文本一次性 POST 给第三方平台（如阿里 DashScope/百炼）。

# 平台 API 往往设有单次最大批量限制（例如 DashScope 强制限制单次最多 10 或 16 条），超限会直接报错 batch size should not be larger than 10。
                for i in range(0, len(texts), EMBED_BATCH):
                    batch = texts[i : i + EMBED_BATCH]
                    # 文档向量化 将每批返回的高维向量拼装合并成一个总的 vectors 列表。长度：最终结果同样是 len(vectors) == len(texts)==len(chunks)
                    vectors.extend(self.embed_model.embed_documents(batch))
                # ---- 阶段4：组装实体并写入（id/vector/text/source/chunk_id）----
                # chunk_id 供 Milvus filter 做细粒度过滤；source 供溯源展示
                data = [
                    {
                        "id": self._next_id() + i,  # 全局自增主键
                        "vector": vectors[i],
                        "text": chunks[i].page_content,
                        "source": os.path.basename(path),  # 仅文件名，便于展示
                        "chunk_id": i,  # 块内序号（filter 用） 记录它是该文档的第几个块，后续如果做上下文重组或只检索某篇文档的前 3 块时，可以利用 Milvus 的 Filter 进行过滤。
                    }
                    for i in range(len(chunks))
                ]
                # ---- 阶段5：写入并强制落盘（flush 后才可被检索到） ----
                self.client.upsert(collection_name=self.collection_name, data=data)
                self.client.flush(collection_name=self.collection_name)
                inserted += len(data)
                # 记录已成功索引的文件名，用于更新 stats 缓存
                indexed_sources.add(safe_src)
            except Exception as e:  # 单个文件失败不影响整体
                failed.append(f"{path}({e})")

        # ---- 索引完成后更新 stats 缓存（避免 stats() 每次查 Milvus 卡住） ----
        # 【性能优化】stats() 改为直接返回缓存，索引完成后在这里更新缓存数据
        if inserted > 0:
            import time as _time
            self._stats_cache = {
                "collection": self.collection_name,
                "chunk_count": inserted,  # 注意：这是本次插入数，不是总数（增量索引时需累加）
                "sources": sorted(indexed_sources),
            }
            self._stats_cache_time = _time.time()

        return {"inserted": inserted, "failed": failed}

    def _next_id(self) -> int:
        """生成下一条记录的全局主键：取当前集合内最大 id + 1。

        【踩坑】早期实现用 count(*)（总条数）作为下一个 id，这在"删除文件"
        后会出大问题：删除后总条数变小，新分配的 id 与仍存在的旧记录 id 重叠，
        upsert 会重复写入 → 集合数据翻倍。改用 max(id)+1 后，id 永不回退，
        删除只造成 id 空洞，不会覆盖或重复。

        核心痛点：为什么不能直接用集合总条数 count(*)？

        如果简单地按“当前有多少条数据”来分配下一个 ID：

        假设库里有 3 条数据，ID 分别是 [0, 1, 2]（总条数 count = 3）。

        如果删除了中间的第 1 条（id=1），库里剩下 [0, 2]，此时总条数变成了 2。

        若用 count(*) 分配新 ID，算出来的下一个 ID 就是 2。

        写入时由于 id=2 已经存在，Milvus 的 upsert 会直接覆盖掉原先的第 2 条数据，造成数据篡改或混乱。

        改用 max(id) + 1 就能保证 ID 永远是单调递增的，哪怕删除了老数据留下空洞，新 ID 也绝不回头覆盖已有记录
        """
        try:
            # 【Milvus 兼容性修复】v2.4.4 不支持 max(id) 聚合查询
            # 改为查询所有 id 后在 Python 中取最大值（数据量小，性能可接受）
            rows = self.client.query(
                collection_name=self.collection_name,
                filter="id >= 0",
                output_fields=["id"],
                limit=16384,  # 取足够多的数据，确保覆盖所有记录
            )
            if rows:
                # 在 Python 中取最大 id，避免使用 Milvus 不支持的聚合函数
                max_id = max(int(row["id"]) for row in rows if "id" in row)
                return max_id + 1
            return 0  # 空集合 → 从 0 开始
        except Exception:
            return 0

    # ==================== 检索：向量 + 阈值 + 元数据过滤 ====================
    def search(
        self,
        query: str,
        top_k: int = config.RETRIEVE_TOP_K,
        score_threshold: Optional[float] = config.SCORE_THRESHOLD,
        source_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        混合检索核心方法。

        参考笔记「(重点)①余弦相似度分数阈值查询」：
          - 先把 query 转向量；
          - client.search 用 COSINE 度量，hit["distance"] 即余弦相似度（越接近1越相关）；
          - score_threshold：低于阈值的片段视为噪声丢弃 → 防大模型"胡说八道"；
          - source_filter：Milvus 原生 filter 元数据过滤（如只看某个文件），
            对应笔记「③多字段组合与元数据过滤检索 (Filter)」。

        返回的每条命中含：text / source / chunk_id / distance。
        """
        # 1. 用户提问转为向量
        query_vector = self.embed_model.embed_query(query)

        # 2. 组装 Milvus filter 表达式（类 SQL 语法）
        filter_expr = ""
        if source_filter:
            # 注意：字符串字段需加引号转义，防止注入式语法错误
            safe = source_filter.replace("'", "")
            filter_expr = f'source == "{safe}"'

        # 3. 执行向量检索：召回阶段取更宽候选集（混合检索的召回），
        #    重排阶段再截断到 top_k，避免关键片段因 top_k 太窄被切掉
        candidate_k = max(top_k, config.RETRIEVE_CANDIDATE_K)
        raw = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            limit=candidate_k,
            output_fields=["text", "source", "chunk_id"], # # 明确声明返回的标量字段列表
            filter=filter_expr or None,
        )

        # 4. 兼容不同 pymilvus 版本的返回结构（单查询可能是嵌套列表）
        hits = raw[0] if raw and isinstance(raw[0], list) else raw

        # 5. 归一化 + 分数阈值过滤（防幻觉关键一步）
        results: list[dict[str, Any]] = []
        for hit in hits:
            distance = float(hit.get("distance", 0.0))
            if score_threshold is not None and distance < score_threshold:
                continue  # 低相关噪声直接丢弃
            entity = hit.get("entity", {})
            results.append(
                {
                    "text": entity.get("text", ""),
                    "source": entity.get("source", "unknown"),
                    "chunk_id": entity.get("chunk_id", 0),
                    "score": round(distance, 4),
                }
            )
        if not results:
            return []

        # 6. 关键词通道 + 加权融合（轻量混合检索）：
        # 纯向量检索（Dense Retrieval）擅长理解抽象语义，但有天然的硬伤：

        # 对专有名词、表格、枚举条款极不敏感。

        # 实际痛点举例：

        # 用户提问：“学校一共有几个校区？”

        # 知识库里正好有一张核心表格片段，写着：“主校区位于...，东校区位于...，西校区位于...”。

        # 纯向量检索在比对语义时，可能会认为这几个词与“几个校区”的整体语义相似度不够高（比如分数只有 0.65），反而把一些废话很多的校园简介（分数 0.72）排到了前排，导致包含真正答案的关键表格被 top_k 硬生生截断过滤掉。


# 如果用户问：“请问我们学校在陕西有几个校区呢？”
# 系统会比对下面的 _STOPWORDS（停用词表），剔除像“请问”、“我们”、“在”、“有几个”、“呢”这种没有实际检索价值的废话词，只提炼出最核心的检索关键词（如 ["陕西", "校区"]）。
        # 删掉用户问题中的口语化问句
        keywords = self._tokenize_query(query)
        # 对上一步 Milvus 召回的一批候选切片逐一打分：检查提炼出的核心关键词在这个片段里出现了几次、覆盖了多少个，算出一个字面匹配分 kw_score。
        if keywords:
            for h in results:
                # 计算去除了口语化后的这些关键词在这篇文档片段(h)中出现了多少次，然后把计算出来的“字面命中得分”记录在这篇片段自身的数据结构里。
                h["kw_score"] = self._keyword_score(h["text"], keywords)
                # 把每个片段(h)原本的“向量分”和刚才算出来的“关键词命中分”合二为一，并把所有候选片段重新排个序。
            self._hybrid_rank(results, config.HYBRID_W_VEC, config.HYBRID_W_KW)

        # 7. 截断到最终 top_k 返回
        return results[:top_k]

    # ==================== 关键词通道（轻量混合检索辅助方法） ====================
    # 【混合检索设计】（工程亮点，面试可讲）
    #   纯向量检索对"口语化问句"召回不足（例：问"有几个校区"时，包含"主校区/东
    #   校区/西校区"的表格片段因语义向量分稍低被 top_k 截断）。企业级 RAG 通常
    #   用「向量 + 稀疏关键词（BM25/SPLADE）双通道 + RRF/加权融合」提升召回。
    #   这里用纯 Python 实现关键词通道（无需额外服务、不装包），与向量通道
    #   加权融合后重排，兼顾"语义相似"与"字面命中"两路信号。
    _STOPWORDS = {
        "的", "了", "几个", "分别", "哪儿", "哪里", "什么", "如何", "怎么",
        "是否", "吗", "呢", "有", "在", "和", "是", "请问", "哪些", "多少",
        "我", "你", "他", "她", "它", "这", "那", "一", "个", "下",
        "为啥", "为什么", "为何", "可", "可以", "能", "要", "想", "给", "向",
        "帮", "介绍", "介绍下", "有关", "关于", "关于这个", "哪些个",
        "信息", "情况", "内容", "具体", "详细", "简单", "相关",
    }

    @classmethod
    def _tokenize_query(cls, query: str) -> list[str]:
        """轻量中文/英文切词：返回有判别力的关键词列表（去停用词）。

        中文按「连续中文段 → 停用词切分」得到 2 字以上子词，
        避免把整句（如"几个校区"）当作一个无法命中的整体。

        按停用词的长度从长到短排序，依次替换成空格。
        例如用户问：“请问学校关于这个奖学金如何申请？”
        优先把“关于这个”、“如何申请”、“请问”全部替换成空格，变成 "  学校  奖学金  "，避免因错误切词切出毫无意义的“何申”、“于这”。
        """
        # 1) 先把多字停用词（疑问/虚词）整体替换为空格，避免切出畸形词
        #    （例："如何申请"若不先替换"如何"，会切出"如何申"这种无意义词）
        q = query
        for stop in sorted((s for s in cls._STOPWORDS if len(s) >= 2), key=len, reverse=True):
            q = q.replace(stop, " ")

        # 2) 提取中英文 token；中文段再按单字停用词切分，过滤 1 字噪声
        words: list[str] = []
        # 英文/数字处理：长度 $\ge 2$ 的单词直接转小写收入（如 "RAG" $\rightarrow$ "rag"，过滤单字母杂音）。中文处理：遇到“单字停用词”（如“的”、“了”、“有”）就切断，且只保留长度 $\ge 2$ 的中文词（len(buf) >= 2）。最终产物：一句话被清洗并切分成核心词列表，例如 ["学校", "奖学金"]。
        for part in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9_]+", q):
            if re.fullmatch(r"[a-zA-Z0-9_]+", part):
                if len(part) >= 2:
                    words.append(part.lower())
                continue
            buf = ""
            for ch in part:
                if ch in cls._STOPWORDS:
                    if len(buf) >= 2:
                        words.append(buf)
                    buf = ""
                else:
                    buf += ch
            if len(buf) >= 2:
                words.append(buf)
        return words

    @staticmethod
    def _keyword_score(text: str, keywords: list[str]) -> float:
        """拿到提炼出的关键词后，负责检查某个切片命中了多少次：
        关键词打分：统计各关键词在片段中的出现次数，长词（>=3 字）加权。

        该分是"字面命中"信号，与向量相似度互补——表格/枚举型文本虽语义分
        略低，但核心词（如"校区""主校区"）命中次数多，融合后即可提升排序。

        词频累计（Term Frequency）：调用原生的 text.count(kw)，算出该关键词在当前切片文本中出现的次数。

        长词加权规则：

        如果是 2 个字的词（如“校区”），命中一次算 1.0 分；

        如果是 3 个字及以上的专有名词（如“奖学金”、“计算机学院”），命中一次算 1.5 分。因为长词的信息量更丰富、判别力更强。
        """
        s = 0.0
        for kw in keywords:
            cnt = text.count(kw)
            if cnt:
                w = 1.5 if len(kw) >= 3 else 1.0
                s += w * cnt
        return s

    @staticmethod
    def _hybrid_rank(results: list[dict[str, Any]], w_vec: float, w_kw: float) -> None:
        """向量分 + 关键词分加权融合，原地按融合分降序重排。

        两路分数先做 min-max 归一化到 [0,1]，再线性加权；
        final = w_vec * vec_norm + w_kw * kw_norm。
        归一化避免量纲差异（向量分 0.6~0.8，关键词分可能是 0~几十）。

        这是最关键的一步算法：解决两路分数“量纲不一致”并重新排序。

        为什么必须归一化（Min-Max Normalization）？

        Milvus 的余弦相似度分数通常在 0.60 ~ 0.85 之间浮动，变化幅度非常小；

        关键词命中分可能是 0，也可能是 15.0（某个词在表格里出现了十几次）。

        如果直接拿 0.7 + 15.0，关键词分会把向量分彻底冲垮，向量检索失去意义。
        """
        if not results:
            return
        vecs = [r["score"] for r in results]
        kws = [r.get("kw_score", 0.0) for r in results]
        v_min, v_max = min(vecs), max(vecs)
        k_min, k_max = min(kws), max(kws)
        v_span = (v_max - v_min) or 1.0
        k_span = (k_max - k_min) or 1.0
        for r, v, k in zip(results, vecs, kws):
            vn = (v - v_min) / v_span
            kn = (k - k_min) / k_span if k_span else 0.0
            r["hybrid_score"] = round(w_vec * vn + w_kw * kn, 4)
        results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # ==================== 上下文组装（溯源格式） ====================
    def build_context(self, query: str, top_k: int = config.RETRIEVE_TOP_K) -> str:
        """
        检索并把命中组装成「带溯源」的上下文，供 Agent 生成回答。

        参考笔记智能回复代码中的组装范式：
          [片段1 | source=xxx | score=0.4821]
          正文...
        """
        results = self.search(query=query, top_k=top_k)
        blocks = []
        # 遍历首个查询的结果列表（rank 从 1 开始编号，适配人类与大模型的自然阅读习惯）
        for rank, hit in enumerate(results, 1):
            blocks.append(
                f"[片段{rank} | source={hit['source']} | score={hit['score']:.4f}]\n"
                f"{hit['text']}"
            )
        return "\n\n".join(blocks)

    # ==================== 知识库健康状态（供监控台） ====================
    # stats() 结果缓存（避免每次请求都查 Milvus，Milvus 恢复时会卡住）
    _stats_cache: dict | None = None
    _stats_cache_time: float = 0
    _stats_cache_ttl: float = 60.0  # 60秒刷新一次（减少 Milvus 查询次数）

    def stats(self) -> dict[str, Any]:
        """返回集合条数、文件清单等统计信息（前端监控台数据源）。
        【关键修复】不查询 Milvus，直接返回内存缓存，避免 Milvus 卡住时阻塞整个后端（uvicorn 单 worker）。
        缓存由两处更新：
          1. 后端启动时异步加载（_async_load_stats）
          2. 索引完成后（index_files）
        如果缓存为空，返回默认结构（chunk_count=0, sources=[]），不阻塞请求。"""
        if self._stats_cache:
            return self._stats_cache
        return {
            "collection": self.collection_name,
            "chunk_count": 0,
            "sources": [],
        }

    def refresh_stats_now(self) -> None:
        """【同步】刷新 stats 缓存：从 Milvus 拉取全量 source，重建「条数 / 文件清单」。

        【为什么需要同步版本】
          index_files() 成功后会把 _stats_cache 更新成"仅本次索引的文件"（增量语义），
          单文件重建索引 / 删除后若直接读缓存，会导致知识库列表里"其它已入库文件误显未索引"。
          因此在单文件操作后必须同步重查一次 Milvus，把缓存恢复到全量真实状态。

        【性能】stats() 本身只读缓存不查 Milvus；这里仅在单文件重建/删除等低频操作后调用，
          一次全量 query(limit=10000) 可接受，避免监控/列表接口被 Milvus 卡住。
        """
        try:
            all_rows = self.client.query(
                collection_name=self.collection_name,
                filter="id >= 0",
                output_fields=["source"],
                limit=10000,
            )
            import time as _time
            self._stats_cache = {
                "collection": self.collection_name,
                "chunk_count": len(all_rows),
                "sources": sorted(set(r.get("source", "") for r in all_rows if r.get("source"))),
            }
            self._stats_cache_time = _time.time()
        except Exception:
            pass  # 刷新失败不影响主流程，下次索引时会再更新

    def refresh_stats_async(self) -> None:
        """【异步】后台线程刷新 stats 缓存（不阻塞请求线程）。
        在后端启动时调用一次；单文件重建后如需不阻塞也可用此方法。"""
        import threading as _threading
        _threading.Thread(target=self.refresh_stats_now, daemon=True).start()
