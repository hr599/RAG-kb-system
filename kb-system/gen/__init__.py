"""生成层（设计 §5.6 / v2 §5.4）。

M4 Phase 2a：非流式 /chat 最小闭环——LLM 客户端 + 编号引用 prompt + 引用后校验 + 拒答文案。
检索层（retrieval/）产出 RetrievedChunk，本层接在其后生成带编号引用的答案。

模块：
    - prompt：编号引用 prompt 模板（chunk [1]…[8] + <document> 防注入）
    - verify：引用后校验（字符级重叠主判 + chat-cheap NLI 二级）
    - client：LLM 客户端（LiteLLM chat-main + FakeGenerator 离线替身）
    - refusal：拒答文案（区分 真无内容 / ACL 收窄）
"""
