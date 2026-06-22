# ==================== 核心依赖库 ====================
# 标准库
import os                          # 文件系统操作（路径、目录、文件读写）
import html                        # HTML转义，防止XSS注入攻击
import json                        # JSON数据序列化/反序列化（会话持久化、配置存储）
import time                        # 同步延迟（重试装饰器）
import asyncio                     # 异步编程（异步重试、并发任务）
import datetime                    # 时间处理（生成会话ID、时间戳）
import functools                   # 函数工具（装饰器保留原函数信息）

# 第三方库
import jieba                       # 中文分词器（BM25检索前置处理）
import requests                    # HTTP请求（天气API调用）
import pandas as pd                # 数据处理（城市编码表读取）
import pytesseract                 # OCR文字识别（扫描版PDF解析）
from PIL import Image              # 图像处理（OCR图片预处理）
import streamlit as st             # Web UI框架（构建交互式聊天界面）

# LangChain生态
from langchain_tavily import TavilySearch          # 网络搜索工具
from langchain.agents import create_agent          # 创建AI代理
from langchain_core.tools import tool              # 工具装饰器（将函数转为Agent可用工具）
from langchain_core.documents import Document      # 文档数据结构（统一文档表示）
from langchain.chat_models import init_chat_model  # 初始化聊天模型
from langchain_community.vectorstores import Chroma  # 向量数据库（知识存储与检索）
from langchain_core.runnables import RunnableConfig  # Agent运行配置
from langchain_community.retrievers import BM25Retriever  # BM25关键词检索器
from langchain.messages import SystemMessage, HumanMessage, AIMessage  # 消息类型
from langchain_community.embeddings import DashScopeEmbeddings  # 文本嵌入模型
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 文本分块工具

# LangChain文档加载器
from langchain_community.document_loaders import (
    TextLoader,               # TXT文本加载器
    PyPDFLoader,              # PDF文本加载器
    Docx2txtLoader,           # Word文档加载器
    CSVLoader,                # CSV表格加载器
    UnstructuredMarkdownLoader  # Markdown文档加载器
)

# 模型与重排序
from FlagEmbedding import FlagReranker  # BGE重排序模型（混合检索结果精排）
from langgraph.checkpoint.memory import InMemorySaver  # 内存检查点（Agent状态持久化）

# ==================== 全局变量与初始化配置 ====================

# 文本嵌入模型（阿里云DashScope）
# 用途：将文本转换为向量表示，用于向量数据库检索
embeddings = DashScopeEmbeddings(
    dashscope_api_key="",
    model="text-embedding-v1",
)

# 城市编码映射表
# 用途：天气查询时，将城市名称转换为区域编码
city_df = pd.read_csv("city.csv")

# 检索器全局缓存（优化混合检索性能）
bm25_retriever = None    # BM25关键词检索器缓存
vector_retriever = None  # 向量检索器缓存

# BGE重排序模型（混合检索结果精排）
# 用途：对混合检索结果进行语义重排序，提升检索精度
reranker = None
try:
    reranker = FlagReranker(
        'BAAI/bge-reranker-v2-m3',  # BGE重排序模型
        use_fp16=True  # 使用半精度加速推理
    )
except Exception as e:
    print(f"BGE模型加载失败: {e}")
    print("将使用默认排序策略")


# ==================== 重试装饰器 ====================

def reagain(max_retries=3, delay=1.0):
    """
    同步重试装饰器
    用途：为同步函数提供自动重试机制，处理网络波动等临时异常
    
    参数:
        max_retries: 最大重试次数，默认3次
        delay: 重试间隔时间（秒），默认1秒
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            for i in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    print(f"第{i + 1}/{max_retries}次重试失败: {e}")
                    if i < max_retries - 1:
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


def asyncreagain(max_retries=3, delay=1.0):
    """
    异步重试装饰器
    用途：为异步函数提供自动重试机制
    
    参数:
        max_retries: 最大重试次数，默认3次
        delay: 重试间隔时间（秒），默认1秒
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for i in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    print(f"第{i + 1}/{max_retries}次重试失败: {e}")
                    if i < max_retries - 1:
                        await asyncio.sleep(delay)
            raise last_exception

        return wrapper

    return decorator

# ==================== LLM模型配置 ====================

# 大模型API密钥（Kimi开放平台）
api_key = "sk-3yWnNC1M4knoz5aS1duuNMg1YghbUgt9hzgSTw42V5xEHlPm"
base_url = "https://api.moonshot.cn/v1"

# 初始化聊天模型（Kimi K2.6）
# 配置说明:
#   - model: 模型名称，Kimi K2.6支持超长上下文
#   - temperature: 0.6平衡创造性和稳定性
#   - thinking: disabled模式加快响应速度
model = init_chat_model(
    model="kimi-k2.6",
    model_provider="openai",
    base_url=base_url,
    api_key=api_key,
    temperature=0.6,
    extra_body={"thinking": {"type": "disabled"}},
)


# ==================== Agent工具集 ====================

@tool
async def weather_search(city: str):
    """
    查询指定城市的天气信息（Agent工具）
    
    参数:
        city (str): 城市名称，如"北京"、"上海"
    
    返回:
        str: 格式化的天气描述（包含天气状况和温度）
    
    实现逻辑:
        1. 通过get_city()将城市名转换为区域编码
        2. 调用APISpace天气API获取实时天气数据
        3. 提取温度和天气文本，格式化返回
    """
    url = "https://eolink.o.apispace.com/456456/weather/v001/now"
    payload = {"areacode": get_city(city)}
    headers = {
        "X-APISpace-Token": "a6i9ca27ixz75zyh0a4493lzw8vrcvdp"
    }
    response = await asyncio.to_thread(requests.get, url, params=payload, headers=headers)
    data = response.json()
    temp = data.get('result').get('realtime').get('temp')
    weather = data.get('result').get('realtime').get('text')
    return f"{city}的天气是{weather},温度是{temp}度"


@tool
async def seacher_vectors(text: str):
    """
    向量检索（Agent工具）
    用途：遍历所有独立向量库，基于语义相似度检索相关文档
    
    参数:
        text (str): 搜索文本
    
    返回:
        str: 检索结果拼接字符串
    
    实现逻辑:
        1. 遍历所有独立向量库
        2. 每个向量库进行向量相似度匹配（k=3）
        3. 合并结果并去重
        4. 使用BGE重排序返回Top-3最相关文档
    
    设计变更:
        - 不再依赖results_db合并库
        - 遍历所有独立向量库进行检索
    """
    all_results = await search_all_vectors(text, k=3)
    
    if not all_results:
        return ""
    
    seen_contents = set()
    unique_docs = []
    for doc in all_results:
        if doc.page_content not in seen_contents:
            seen_contents.add(doc.page_content)
            unique_docs.append(doc)
    
    if len(unique_docs) > 1:
        final_docs = BGE_reranker(unique_docs, text)
        return " ".join([doc.page_content for doc in final_docs])
    else:
        return " ".join([doc.page_content for doc in unique_docs])


@tool
async def seacher_keywords(text: str):
    """
    BM25关键词检索（Agent工具）
    用途：遍历所有独立向量库，基于关键词匹配检索相关文档
    
    参数:
        text (str): 搜索文本
    
    返回:
        str: 检索结果拼接字符串
    
    实现逻辑:
        1. 加载所有向量库中的文档
        2. 使用jieba分词预处理文本
        3. 创建BM25检索器进行关键词匹配
        4. 返回Top-3关键词匹配文档
    
    设计变更:
        - 不再依赖results_db合并库
        - 遍历所有独立向量库加载文档
    """
    all_docs = await load_all_documents()
    
    if not all_docs:
        return ""
    
    bm25_retriever = BM25Retriever.from_documents(
        documents=all_docs,
        preprocess_func=chinese_tokenizer
    )
    bm25_retriever.k = 3
    results = await asyncio.to_thread(bm25_retriever.invoke, text)
    return " ".join([doc.page_content for doc in results])


async def load_all_documents() -> List[Document]:
    """
    加载所有向量库中的文档
    
    返回:
        List[Document]: 所有向量库中的文档列表
    
    逻辑:
        1. 获取所有向量库路径
        2. 遍历每个向量库
        3. 加载文档并合并
    """
    all_docs = []
    db_paths = get_all_databases()
    
    for db_path in db_paths:
        try:
            db = await asyncio.to_thread(Chroma,
                                         persist_directory=db_path,
                                         embedding_function=embeddings
                                         )
            data = await asyncio.to_thread(db.get)
            docs = [Document(page_content=content, metadata=meta or {}) 
                    for content, meta in zip(data['documents'], data['metadatas'])]
            all_docs.extend(docs)
        except Exception as e:
            print(f"加载向量库 {db_path} 失败: {e}")
    
    return all_docs


async def search_all_vectors(text: str, k: int = 3) -> List[Document]:
    """
    遍历所有向量库进行向量检索
    
    参数:
        text (str): 搜索文本
        k (int): 每个向量库返回的结果数
    
    返回:
        List[Document]: 合并后的向量检索结果
    """
    all_results = []
    db_paths = get_all_databases()
    
    tasks = []
    for db_path in db_paths:
        async def search_db(db_path):
            try:
                db = await asyncio.to_thread(Chroma,
                                             persist_directory=db_path,
                                             embedding_function=embeddings
                                             )
                results = await asyncio.to_thread(db.similarity_search, text, k=k)
                return results
            except Exception as e:
                print(f"向量检索 {db_path} 失败: {e}")
                return []
        
        tasks.append(search_db(db_path))
    
    results_list = await asyncio.gather(*tasks)
    
    for results in results_list:
        all_results.extend(results)
    
    return all_results


@tool
async def seacher_hybrid(text: str):
    """
    混合检索（Agent工具）
    用途：遍历所有独立向量库，结合BM25关键词检索和向量检索，通过BGE重排序提升检索精度
    
    参数:
        text (str): 搜索文本
    
    返回:
        str: 重排序后的检索结果
    
    实现逻辑:
        1. 加载所有向量库中的文档
        2. 并行执行BM25检索（k=15）和多向量库向量检索（每个k=3）
        3. 合并结果并去重
        4. 使用BGE重排序模型对合并结果进行语义精排
        5. 返回Top-3最相关文档
    
    设计变更:
        - 不再依赖results_db合并库
        - 遍历所有独立向量库进行检索
        - 避免数据冗余和更新延迟问题
    """
    global bm25_retriever, vector_retriever
    
    all_docs = await load_all_documents()
    
    if not all_docs:
        return ""
    
    bm25_retriever = BM25Retriever.from_documents(
        documents=all_docs,
        preprocess_func=chinese_tokenizer
    )
    bm25_retriever.k = 15
    
    bm25_task = asyncio.to_thread(bm25_retriever.invoke, text)
    vector_task = search_all_vectors(text, k=3)
    
    bm25_results, vector_results = await asyncio.gather(bm25_task, vector_task)
    
    hybrid_results = bm25_results + vector_results
    
    seen_contents = set()
    unique_docs = []
    for doc in hybrid_results:
        if doc.page_content not in seen_contents:
            seen_contents.add(doc.page_content)
            unique_docs.append(doc)
    
    if len(unique_docs) > 1:
        final_docs = BGE_reranker(unique_docs, text)
        return " ".join([doc.page_content for doc in final_docs])
    else:
        return " ".join([doc.page_content for doc in unique_docs])


# ==================== 网络搜索工具 ====================
# 用途：作为私有知识库的补充，当知识库无答案时进行网络搜索
web_search = TavilySearch(
    max_results=5,
    topic="general",
    tavily_api_key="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"
)


# ==================== 文件解析器模块 ====================
# 用途：根据文件后缀自动选择对应的解析工具，支持多种文档格式
# 设计模式：策略模式 + 字典映射

def load_txt(file_path: str) -> List[Document]:
    """解析TXT文本文件"""
    loader = TextLoader(file_path, encoding="utf-8", autodetect_encoding=False)
    return loader.load()


def load_md(file_path: str) -> List[Document]:
    """解析Markdown文件"""
    loader = UnstructuredMarkdownLoader(file_path)
    return loader.load()


def load_json(file_path: str) -> List[Document]:
    """解析JSON文件（序列化为可读文本）"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    content = json.dumps(data, ensure_ascii=False, indent=4)
    return [Document(page_content=content, metadata={"source": file_path})]


def load_docx(file_path: str) -> List[Document]:
    """解析Word文档"""
    loader = Docx2txtLoader(file_path)
    return loader.load()


def load_csv(file_path: str) -> List[Document]:
    """解析CSV表格文件"""
    loader = CSVLoader(file_path, encoding="utf-8")
    return loader.load()


def is_pdf_scanned(file_path: str) -> bool:
    """判断PDF是否为扫描件（图片格式）"""
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        total_text = " ".join([doc.page_content for doc in documents])
        return len(total_text.strip()) < 10
    except Exception:
        return True


def load_pdf(file_path: str) -> List[Document]:
    """
    解析PDF文件（智能判断扫描件/纯文本）
    
    逻辑:
        1. 判断是否为扫描件（is_pdf_scanned）
        2. 如果是扫描件：使用pdf2image转换为图片，再用pytesseract进行OCR识别
        3. 如果是纯文本：直接使用PyPDFLoader提取文本
    """
    if is_pdf_scanned(file_path):
        try:
            from pdf2image import convert_from_path
            pages = convert_from_path(file_path)
            documents = []
            for i, page in enumerate(pages):
                text = pytesseract.image_to_string(page, lang="chi_sim+eng")
                documents.append(Document(
                    page_content=text,
                    metadata={"source": file_path, "page": i + 1, "type": "scanned"}
                ))
            return documents
        except ImportError:
            print("pdf2image未安装,尝试使用PyPDFLoader")
        except Exception as e:
            print(f"OCR解析失败: {e},尝试使用PyPDFLoader")

    loader = PyPDFLoader(file_path)
    documents = loader.load()
    for doc in documents:
        doc.metadata["type"] = "text"
    return documents


# 文件后缀到解析函数的映射表
# 用途：实现策略模式，根据文件后缀自动路由到对应解析器
LOADER_MAP = {
    ".txt": load_txt,          # 纯文本文件
    ".md": load_md,            # Markdown文件
    ".markdown": load_md,      # Markdown文件（别名）
    ".json": load_json,        # JSON文件
    ".docx": load_docx,        # Word文档
    ".csv": load_csv,          # CSV表格
    ".pdf": load_pdf,          # PDF文件（智能识别扫描件/纯文本）
}


def load_document(file_path: str) -> List[Document]:
    """
    文件解析统一入口函数
    
    参数:
        file_path: 文件路径
    
    返回:
        List[Document]: 解析后的文档对象列表
    
    逻辑:
        1. 提取文件后缀并转换为小写
        2. 在LOADER_MAP中查找对应的解析函数
        3. 调用解析函数并返回结果
        4. 如果后缀不在映射表中，抛出ValueError
    """
    file_ext = os.path.splitext(file_path)[1].lower()
    if file_ext not in LOADER_MAP:
        raise ValueError(f"不支持的文件格式: {file_ext}")
    loader_func = LOADER_MAP[file_ext]
    return loader_func(file_path)


# ==================== 通用工具类 ====================

def get_system_prompt(name="CC", nature="开朗活泼"):
    """
    生成Agent系统提示词模板
    
    参数:
        name (str): AI助手的名称,默认为"CC"
        nature (str): AI助手的性格特点描述,默认为"开朗活泼"
    
    返回:
        str: 完整的系统提示词字符串
    
    提示词结构:
        1. 身份设定: 定义AI的角色和职责
        2. 性格特点: 控制AI的说话风格和个性
        3. 操作流程: 规定工具使用的优先级顺序
           - 天气查询 → 知识检索 → 网络搜索 → 评估排序 → 结构化输出
        4. 注意事项: 强调优先使用私有知识库
    """
    return f"""
    # ==================== 身份设定 ====================
    # 告诉AI它是谁,扮演什么角色
    你是{name},是我的小助理

    # ==================== 性格特点 ====================
    # 定义AI的说话风格和个性
    你{nature}。

    # ==================== 操作流程 ====================
    # 规定AI处理问题的步骤和优先级
    1. 查询天气: 使用weather_search工具获取天气信息
    2. 知识检索: 优先使用seacher_hybrid工具从私有知识库搜索相关信息,
       如果无结果,则使用seacher_vectors和seacher_keywords工具
    3. 信息检索: 如知识库无结果,使用web_search工具进行网络搜索
    4. 多维度评估与排序: 从关联程度和时效性两个维度对检索到的内容进行量化打分,
       并根据得分排序,将关联程度高和时效性强的内容排名靠前
    5. 结构化输出: 把排序后的内容整理成一份清晰的报告,要包含重点、内容和打分逻辑

    # ==================== 注意事项 ====================
    # 强调工具使用的优先级顺序
    请严格按照流程执行,优先使用私有知识库,其次使用网络搜索,最后才自己发挥
    """


@reagain
def save_session():
    """
    保存当前会话信息到JSON文件
    
    功能:
        将AI助手配置和会话数据持久化保存到本地文件系统
        文件名格式: session/{session_name}.json
    
    注意:
        - 需要st.session_state.session_name存在才会执行保存
        - 如果session目录不存在会自动创建
        - 使用UTF-8编码确保中文正常显示
    """
    if st.session_state.session_name:
        session_data = {
            "name": st.session_state.name,
            "nature": st.session_state.nature,
            "session_name": st.session_state.session_name,
            "chat_history": st.session_state.chat_history,
            "session_summary": st.session_state.session_summary,
        }
        if not os.path.exists("session"):
            os.mkdir("session")
        with open(f"session/{st.session_state.session_name}.json", "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=4)
            print("保存成功")


@reagain
def get_city(city: str) -> int:
    """
    城市编码查询
    
    参数:
        city (str): 城市名称,支持区/县、市、省三级查询
    
    返回:
        int: 城市区域编码,用于天气API查询
    
    查询优先级:
        1. 区县级别匹配(district字段)
        2. 市级匹配(city字段)
        3. 省级匹配(province字段)
        4. 默认返回北京编码(101010100)
    """
    match = city_df[city_df["district"] == city]
    if not match.empty:
        return match.iloc[0]["areacode/城市ID"]
    match = city_df[city_df["city"] == city]
    if not match.empty:
        return match.iloc[0]["areacode/城市ID"]
    match = city_df[city_df["province"] == city]
    if not match.empty:
        return match.iloc[0]["areacode/城市ID"]
    return 101010100


@asyncreagain
async def knowledge_base(path: str = "./db"):
    """
    初始化或加载Chroma向量知识库
    
    功能:
        - 首次运行时: 从test.txt加载文本,分块后创建向量数据库
        - 后续运行: 直接从持久化存储加载已创建的向量库
    
    参数:
        path (str): 向量库存储路径,默认为"./db"
    
    返回:
        Chroma: Chroma向量数据库实例
    
    技术细节:
        - 使用DashScope text-embedding-v1模型生成向量
        - 文本分块大小: 1000字符,重叠100字符
        - 支持多种分隔符进行智能分块(段落、句子、标点等)
        - 向量库持久化存储在指定目录
    """
    db_path = path
    exists = await asyncio.to_thread(os.path.exists, db_path)
    if not exists:
        loader = TextLoader("test.txt", encoding="utf-8")
        docs = await asyncio.to_thread(loader.load)
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
        )
        chunks = text_splitter.split_documents(docs)
        
        db = await asyncio.to_thread(Chroma.from_documents,
                                     documents=chunks,
                                     embedding=embeddings,
                                     persist_directory=db_path
                                     )
        return db
    else:
        db = await asyncio.to_thread(Chroma,
                                     persist_directory=db_path,
                                     embedding_function=embeddings
                                     )
        return db


def chinese_tokenizer(text: str) -> List[str]:
    """
    中文分词器
    用途: 将中文文本切分为词语列表，供BM25检索器使用
          提高中文关键词匹配的准确性
    """
    return list(jieba.cut(text))


def BGE_reranker(docs: List[Document], query: str) -> List[Document]:
    """
    BGE重排序（混合检索结果精排）
    
    参数:
        docs (List[Document]): 待排序的文档列表
        query (str): 用户查询文本
    
    返回:
        List[Document]: 排序后的文档列表（Top-3）
    
    实现逻辑:
        1. 构建(query, doc)配对列表
        2. 使用BGE模型计算语义相似度分数（0-1）
        3. 按分数降序排序
        4. 返回Top-3文档
    
    容错:
        - 如果reranker未加载，直接返回原文档列表
        - 发生异常时返回原文档列表
    """
    try:
        if reranker:
            pairs = [(query, doc.page_content) for doc in docs]
            scores = reranker.compute_score(pairs, normalize=True)
            scored_docs = list(zip(docs, scores))
            ranked_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)
            return [doc for doc, score in ranked_docs[:3]]
        else:
            return docs
    except Exception as e:
        print(e)
        return docs


@reagain
def upload_loader(file: str):
    """
    文档上传功能
    
    参数:
        file (str): 临时文件路径
    
    返回:
        str: 成功返回向量库名称(db_xxx),失败返回错误信息
    
    实现逻辑:
        1. 检查文件是否存在
        2. 使用load_document解析文件内容
        3. 文本分块(1000字符,重叠100字符)
        4. 创建或追加到独立的Chroma向量库(不再合并到results_db)
        5. 持久化向量库
        6. 删除临时文件
    
    设计变更:
        - 向量库保持独立存储,检索时遍历所有向量库
        - 避免数据冗余和更新延迟问题
    """
    try:
        if os.path.exists(file):
            file_name = os.path.splitext(os.path.basename(file))[0]
            documents = load_document(file)
            if not documents:
                print("❌ 文档内容为空")
                return "文档内容为空"

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=100,
                separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
            )
            chunks = text_splitter.split_documents(documents)
            db_name = f"db_{file_name}"
            persist_directory = f"./{db_name}"
            
            if not os.path.exists(persist_directory):
                db = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=persist_directory
                )
            else:
                db = Chroma(
                    persist_directory=persist_directory,
                    embedding_function=embeddings
                )
                db.add_documents(chunks)
            
            db.persist()
            os.remove(file)
            return db_name
        else:
            return f"上传文件不存在"
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"处理失败: {str(e)}"


def get_all_databases():
    """
    获取所有已上传的向量库列表
    
    返回:
        List[str]: 向量库路径列表
    
    逻辑:
        1. 扫描当前目录下所有以db_开头的文件夹
        2. 包含默认的./db路径
    """
    db_paths = []
    for item in os.listdir("."):
        if item.startswith("db_") and os.path.isdir(item):
            db_paths.append(f"./{item}")
    if os.path.exists("./db"):
        db_paths.append("./db")
    return db_paths


@asyncreagain
async def rs_db(db_name: str):
    """
    合并向量库到results_db
    
    参数:
        db_name (str): 向量库名称
    
    返回:
        Chroma: 合并后的results_db实例
    
    实现逻辑:
        1. 加载指定的向量库
        2. 获取所有文档和元数据
        3. 如果results_db不存在,创建并初始化(包含test.txt数据)
        4. 如果results_db存在,直接加载
        5. 将新文档添加到results_db
        6. 持久化保存
    
    设计目的:
        将多个独立上传的向量库合并到统一的results_db中,
        实现全局知识检索
    """
    global embeddings
    db_path = f"./{db_name}"
    
    db = await asyncio.to_thread(Chroma,
                                 persist_directory=db_path,
                                 embedding_function=embeddings
                                 )
    
    data = await asyncio.to_thread(db.get)
    documents = data['documents']
    metadatas = data['metadatas']

    docs = [
        Document(page_content=content, metadata=meta or {})
        for content, meta in zip(documents, metadatas)
    ]
    
    exists = await asyncio.to_thread(os.path.exists, "./results_db")
    if not exists:
        loader = TextLoader("test.txt", encoding="utf-8")
        test_docs = await asyncio.to_thread(loader.load)
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
        )
        chunks = text_splitter.split_documents(test_docs)
        
        results_db = await asyncio.to_thread(Chroma.from_documents,
                                             documents=chunks,
                                             embedding=embeddings,
                                             persist_directory="./results_db"
                                             )
    else:
        results_db = await asyncio.to_thread(Chroma,
                                             persist_directory="./results_db",
                                             embedding_function=embeddings
                                             )
    
    await asyncio.to_thread(results_db.add_documents, docs)
    await asyncio.to_thread(results_db.persist)
    return results_db


def filter_input(text: str) -> str:
    """
    敏感词过滤与安全防护
    
    参数:
        text (str): 用户输入文本
    
    返回:
        str: 过滤后的文本
    
    安全措施:
        1. SQL注入防护: 过滤特殊字符(' ",;-- OR AND UNION)
        2. XSS防护: HTML转义
        3. 长度限制: 超过1000字符截断
    """
    # 防止SQL注入
    sql_patterns = ["'", "\"", ";", "--", " OR ", " AND ", " UNION "]
    for pattern in sql_patterns:
        text = text.replace(pattern, "")
    # 防止XSS注入
    text = html.escape(text)
    # 输入长度限制1000词
    UserInput = text
    if len(UserInput) > 1000:
        UserInput = UserInput[:1000]
        print("输入文本长度超过1000词,已截断")
    return UserInput


# ==================== 会话摘要模块 ====================
# 用途：解决长对话上下文丢失问题，通过摘要机制保留早期对话关键信息
# 设计理念：混合上下文 = 会话摘要 + 最近3轮对话

@asyncreagain
async def needs_session_summary(query: str, chat_history: list, session_summary: str = "") -> bool:
    """
    判断是否需要使用会话摘要
    
    参数:
        query (str): 当前用户查询
        chat_history (list): 完整聊天历史
        session_summary (str): 当前会话摘要
    
    返回:
        bool: True需要摘要, False不需要
    
    判断逻辑:
        1. 快速判断: 对话轮次<=6或无摘要时,直接返回False
        2. LLM判断: 通过大模型分析查询是否依赖早期上下文
           - 包含指代早期内容的词汇("之前说的"、"那个方案")
           - 依赖早期定义的概念或参数
           - 与最近3轮无关但与更早对话相关
    
    输出约束:
        - 强制JSON格式输出{"need_summary": true/false, "reason": "..."}
        - 多层解析容错: JSON解析 → 字符串匹配 → 关键词回退
    """
    if len(chat_history) <= 6:
        return False

    if not session_summary:
        return False

    recent_messages = chat_history[-4:]
    recent_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_messages])

    prompt = f"""判断以下用户查询是否需要参考早期对话上下文（第1轮到最近3轮之前的内容）才能正确理解：

最近3轮对话:
{recent_text}

当前用户查询: {query}

请分析：
1. 查询是否包含指代早期对话内容的词汇（如"之前说的"、"那个方案"、"之前讨论的"等）
2. 查询是否依赖早期对话中定义的概念、方案或参数
3. 查询是否与最近3轮对话主题无关，但与更早的对话相关

请严格按照以下JSON格式输出，不要添加任何额外内容：
{{"need_summary": true/false, "reason": "简要说明判断理由"}}"""

    try:
        response = await model.ainvoke([HumanMessage(content=prompt)])
        answer = response.content.strip()
        
        try:
            result = json.loads(answer)
            return bool(result.get("need_summary", False))
        except json.JSONDecodeError:
            answer_text = answer.replace(" ", "").replace("\\n", "")
            if '"need_summary":true' in answer_text or '"need_summary": true' in answer_text:
                return True
            elif '"need_summary":false' in answer_text or '"need_summary": false' in answer_text:
                return False
            else:
                return answer == "是"
    except Exception as e:
        print(f"摘要必要性判断失败: {e}")
        return False


@asyncreagain
async def update_session_summary(chat_history: list, current_summary: str = "") -> str:
    """
    更新会话摘要
    
    参数:
        chat_history (list): 完整聊天历史
        current_summary (str): 当前会话摘要
    
    返回:
        str: 更新后的会话摘要
    
    更新策略:
        1. 对话轮次<6时,不生成摘要(上下文可完整保留)
        2. 首次生成: 基于最近6条消息生成初始摘要
        3. 增量更新: 基于已有摘要+最新6条消息更新
    
    设计目的:
        通过定期压缩历史对话,保留关键信息,
        使得第100轮对话仍能访问第1轮的重要内容
    """
    if len(chat_history) < 6:
        return ""

    recent_messages = chat_history[-6:]
    recent_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_messages])

    if not current_summary:
        prompt = f"""请总结以下对话内容，提取关键信息和主题：

对话内容:
{recent_text}

请输出简洁的摘要，包含对话的主要主题、关键事实和用户意图。"""
    else:
        prompt = f"""请根据最新对话更新以下会话摘要：

现有摘要:
{current_summary}

最新对话:
{recent_text}

请输出更新后的摘要，保留已有关键信息并添加新内容，保持简洁。"""

    try:
        response = await model.ainvoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        print(f"会话摘要更新失败: {e}")
        return current_summary


async def build_hybrid_context(query: str, chat_history: list, session_summary: str = "", recent_rounds: int = 3) -> str:
    """
    构建混合上下文（会话摘要 + 最近对话）
    
    参数:
        query (str): 当前用户查询
        chat_history (list): 完整聊天历史
        session_summary (str): 当前会话摘要
        recent_rounds (int): 保留最近几轮对话,默认3轮
    
    返回:
        str: 格式化的上下文字符串
    
    上下文结构:
        【会话摘要】(按需添加)
        【最近对话】(始终保留)
    
    优化目标:
        - 减少Token消耗: 只有必要时才加入会话摘要
        - 保证准确性: 最近对话始终完整保留
    """
    parts = []

    needs_summary = await needs_session_summary(query, chat_history, session_summary)
    if needs_summary and session_summary:
        parts.append(f"【会话摘要】\n{session_summary}")

    recent_history = chat_history[-recent_rounds * 2:] if len(chat_history) >= recent_rounds * 2 else chat_history
    if recent_history:
        recent_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
        parts.append(f"【最近对话】\n{recent_text}")

    return "\n\n".join(parts)


# ==================== Query改写模块 ====================
# 用途：将用户的模糊查询改写为清晰完整的查询
# 解决问题：回指引用、模糊指代、确认类提问等场景的上下文理解

@asyncreagain
async def rewrite_query(query: str, chat_history: list, session_summary: str = "") -> dict:
    """
    Query改写函数
    
    参数:
        query (str): 用户原始查询
        chat_history (list): 聊天历史
        session_summary (str): 会话摘要
    
    返回:
        dict: {
            "original_query": str,  # 原始查询
            "rewritten_query": str, # 改写后的查询
            "rewritten": bool       # 是否被改写
        }
    
    改写场景:
        1. 模糊指代("那个"、"这个") → 推断具体内容
        2. 回指引用("刚才"、"之前说的") → 补全上下文
        3. 确认类("那行"、"好") → 继承之前的选项
        4. 修改变更("改成xxx") → 修改指定字段,继承其他
    
    实现逻辑:
        1. 构建混合上下文(摘要+最近对话)
        2. 调用LLM进行语义理解和改写
        3. 判断改写是否有效(长度>3且与原查询不同)
    """
    context = await build_hybrid_context(query, chat_history, session_summary)

    rewrite_prompt = f"""你是一个智能查询改写助手。请根据上下文将用户的模糊查询改写为清晰、完整的查询。

上下文信息:
{context}

当前用户查询: {query}

请分析用户查询是否存在模糊指代、回指引用或需要确认的内容，并根据上下文进行改写：
1. 如果查询清晰完整，可保持原样
2. 如果存在模糊指代（如"那个"、"这个"、"刚才"、"之前说的"等），请根据上下文推断具体指代内容
3. 如果是确认或修改请求，请继承之前的上下文信息并补全完整
4. 如果查询简短但语义明确，可适当扩展使其更加完整

请直接输出改写后的完整查询，不要添加任何解释。"""

    try:
        response = await model.ainvoke([HumanMessage(content=rewrite_prompt)])
        rewritten_query = response.content.strip()

        if rewritten_query and rewritten_query != query and len(rewritten_query) > 3:
            return {
                "original_query": query,
                "rewritten_query": rewritten_query,
                "rewritten": True
            }
    except Exception as e:
        print(f"Query改写失败: {e}")

    return {
        "original_query": query,
        "rewritten_query": query,
        "rewritten": False
    }


# ==================== 创建AI代理 ====================
# Agent是整个系统的核心,负责接收用户查询、选择工具、生成回答
agent = create_agent(
    model=model,
    system_prompt=get_system_prompt(),
    checkpointer=InMemorySaver(),
    tools=[web_search, weather_search, seacher_vectors, seacher_keywords, seacher_hybrid],
)


# ==================== Streamlit会话状态初始化 ====================
# st.session_state是Streamlit的全局状态存储,用于在页面刷新间保持数据
# 状态字段说明:
#   chat_history: 聊天历史记录(列表)
#   name: AI助手名称
#   nature: AI助手性格描述
#   session_name: 当前会话ID(时间戳格式)
#   thread_id: Agent线程ID(用于LangGraph状态追踪)
#   session_summary: 会话摘要(解决长对话上下文丢失)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "name" not in st.session_state:
    st.session_state.name = "CC"
if "nature" not in st.session_state:
    st.session_state.nature = "甜美可爱,回答会附带一些表情包"
if "session_name" not in st.session_state:
    st.session_state.session_name = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "default_thread"
if "session_summary" not in st.session_state:
    st.session_state.session_summary = ""


# ==================== 侧边栏控制面板 ====================
with st.sidebar:
    # 新建对话按钮
    st.sidebar.subheader("控制面板")
    if st.button("新建对话", width="stretch"):
        if st.session_state.session_name:
            save_session()  # 先保存当前会话
        st.session_state.chat_history = []
        st.session_state.session_name = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        st.session_state.thread_id = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        st.rerun()

    # 历史会话列表(从session目录加载)
    if os.path.exists("session"):
        session_files = [f for f in os.listdir("session") if f.endswith(".json")]
        for session_file in session_files:
            if st.button(session_file):
                with open(f"session/{session_file}", "r", encoding="utf-8") as f:
                    session_data = json.load(f)
                    st.session_state.name = session_data["name"]
                    st.session_state.nature = session_data["nature"]
                    st.session_state.session_name = session_data["session_name"]
                    st.session_state.chat_history = session_data.get("chat_history", [])
                    st.session_state.thread_id = session_data.get("session_name", "default_thread")
                    st.session_state.session_summary = session_data.get("session_summary", "")

    # AI助手配置
    st.sidebar.subheader("伴侣信息")
    name = st.sidebar.text_input("姓名", placeholder="请输入你的伴侣姓名", value=st.session_state.name)
    if name:
        st.session_state.name = name

    nature = st.sidebar.text_input("性格", placeholder="请输入你的伴侣性格", value=st.session_state.nature)
    if nature:
        st.session_state.nature = nature

        # 文件上传区域
        st.sidebar.subheader("📤 上传知识库文档")
        uploaded_file = st.file_uploader(
            "选择文件",
            type=['txt', 'pdf', 'docx', 'md', 'json', 'csv'],
            help="支持 TXT、PDF、Word、Markdown、JSON、CSV 格式"
        )

        if uploaded_file:
            st.write(f"📄 文件名: {uploaded_file.name}")
            st.write(f"📏 文件大小: {uploaded_file.size / 1024:.2f} KB")

            if st.button("📥 上传并建立向量库", use_container_width=True):
                with st.spinner("正在处理文档..."):
                    temp_file = f"temp_{uploaded_file.name}"
                    with open(temp_file, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    result = upload_loader(temp_file)

                    if result.startswith("db_"):
                        st.success(f"✅ 上传成功！向量库: {result}")
                        st.rerun()  # 刷新页面更新列表
                    else:
                        st.error(f"❌ 上传失败: {result}")

        # ===== 已上传的文件列表 =====
        st.sidebar.subheader("📚 已上传的知识库")

# ==================== 主界面 ====================
# 聊天界面的核心渲染区域
st.title("🤖AI智能助手")

# ==================== 显示聊天历史 ====================
# 遍历所有历史消息,按角色(user/assistant)分别渲染消息气泡
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# ==================== 获取用户输入 ====================
prompt = st.chat_input("请输入你的问题...")

if prompt:
    # 安全过滤: 防止SQL注入、XSS攻击
    prompt = filter_input(prompt)

    # ==================== Query改写 ====================
    # 将模糊查询改写为清晰完整的查询,解决上下文理解问题
    rewrite_result = asyncio.run(rewrite_query(prompt, st.session_state.chat_history, st.session_state.session_summary))
    final_prompt = rewrite_result["rewritten_query"]

    # ==================== 显示用户消息 ====================
    with st.chat_message("user"):
        st.write(prompt)
        # 如果查询被改写,显示改写后的内容
        if rewrite_result["rewritten"]:
            st.caption(f"🔄 已优化为: {final_prompt}")
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # ==================== AI响应处理 ====================
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("🤔 正在思考...")

        try:
            # 调用LangChain Agent处理用户查询
            # thread_id用于LangGraph追踪会话状态
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            response = agent.stream(
                {"messages": [HumanMessage(content=final_prompt)]},
                config=config
            )

            # 提取AI回复内容
            ai_response = response["messages"][-1].content
            ai_response = html.escape(ai_response)  # XSS防护
            message_placeholder.markdown(ai_response)

            # 保存对话历史
            st.session_state.chat_history.append({"role": "assistant", "content": ai_response})

            # 定期更新会话摘要(每6条消息更新一次)
            # 目的: 保留早期对话关键信息,解决长对话上下文丢失
            if len(st.session_state.chat_history) % 6 == 0:
                st.session_state.session_summary = asyncio.run(
                    update_session_summary(st.session_state.chat_history, st.session_state.session_summary)
                )

            # 持久化保存会话(防止页面刷新丢失数据)
            save_session()

        except Exception as e:
            # 错误处理: 显示错误信息
            error_msg = f"❌ 发生错误: {str(e)}"
            message_placeholder.markdown(error_msg)
            st.error(f"详细错误: {e}")