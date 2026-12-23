# 企业知识库

每个库拥有独立的文档集合和嵌入配置。控制台可导入 UTF-8 文本、Markdown、JSON，结构化条目序列化为文本。若要处理扫描件、PDF 或 Word，先在外部提取文本。文档接口接收 title 和 content 字符串，内容按段落、句子、空格、字符依次寻找分割点，默认每块 512 字符，重叠 48 字符。chunk_size 可设为 8 到 8192，overlap 须小于块长一半。单次最多 4096 块，HTTP 请求上限 16 MiB。

未配置 embedding_model 时使用 512 维词项哈希向量，适合离线演示与关键词检索。配置后使用所选的 OpenAI 兼容模型生成向量。同一库导入和检索须使用相同模型，变更提供商、维度或模型版本时新建库并重新导入。使用云端嵌入和问答模型前确认文档可以外发。

查询取英文词和中文单字、双字组合。向量余弦相似度与 FTS5 BM25 各取前 100 项，使用 RRF 融合，各通道贡献为 1 / (60 + 排名)，top_k 最大 50。余弦计算扫描当前库所有向量，适用于中小型数据集。score 是排序分数。问答返回 answer 和 citations，引用包含文档 ID、标题、分块序号、原文与分数。

控制面使用 /api/v1/knowledge-bases 前缀。POST 创建库，POST /{id}/documents 导入，GET /{id}/chunks 查看分块，POST /{id}/search 检索，POST /{id}/ask 额外传 model 生成回答。删除库会一起删除分块和索引。开放接口仅暴露检索，问答可通过授权流程调用。

```sh
curl -H "Authorization: Bearer $OMNI_ADMIN_KEY" -H "Content-Type: application/json" \
  http://127.0.0.1:8080/api/v1/knowledge-bases/sop/ask \
  -d '{"query":"质检发现缺陷后做什么","top_k":3,"model":"demo"}'
```
