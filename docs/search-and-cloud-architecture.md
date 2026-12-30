# 文献库检索与云端零成本后端架构（2026-12-30 实测沉淀）

这份文档记录 Bibliotheca（文献库）混合检索、Cloudflare Workers AI 零成本部署、Workers Free 套餐限制与离线兜底的完整做法。目标读者是后续维护这个仓库或想把同一套「白嫖云端 + 扎实本地兜底」模式搬到别的检索项目上的人。

一句话架构：**页面和本地索引放在 GitHub Pages（`hhxpoint.github.io/library/`），云端增强放在 Cloudflare Workers + Workers AI（`biblio-api.hhxpoint.me`），不依赖任何自购 VPS。云端活着时走 bge-m3 向量 + BM25 + Llama 70B 综述；云端挂了或域名失效时，浏览器自动降级到本地离线索引，检索与统计综述照常可用。**

## 1. 混合检索算法：不是只调一个大模型

核心代码在 `workers/library-api/src/hybrid-core.mjs`，主站本地 Web Worker 用的是同一份文件的副本（主站路径 `src/scripts/lib/hybrid-core.mjs`）。**改这份文件必须两份同步并保持字节一致**，否则线上云端结果和本地离线结果会不一致。

### 1.1 四路信号与融合

1. **BM25 词法检索**：离线构建倒排索引 `lex`（含 `idf`、词频、文档长度归一 `k1, b, avgdl`），支持中英文分词与短语权重。BM25 对专有名词、模型名（如 `Qwen2.5`、`GRPO`）、会议缩写最稳，不会像纯向量那样把精确型号名稀释掉。
2. **语义向量检索**：Workers AI 的 `@cf/baai/bge-m3` 输出 1024 维向量，离线用 PCA 投影矩阵 `pcaw.bin` 降到 128 维再量化，索引体积和点积开销都缩小一个量级。6 个 `vec-*.bin.gz` 分片合计约 18MB。
3. **概念锚点兜底（防 bge-m3 偶发抽风）**：Workers AI 免费模型偶发返回错误或超时，不能直接把向量检索判死刑。离线准备 `concepts.json`（领域概念词表及权重）和 `cvec`（概念对应的预计算 128 维向量，int8，scale 250）。当查询没拿到 `qVec` 时，`encodeQueryConcepts` 按词表命中概念并做特异度加权与重叠冗余衰减，合成 `concept-anchor` 向量顶上（`hybrid-core.mjs:347`、`hybrid-core.mjs:677`）。
4. **结构化筛选与分类意图**：12 组 74 叶分类标签（`tags`）、会议、年份、奖项/报告等级（`p` 与 `flags`/`aw` 都要看，Best/Outstanding 在奖项 `aw` 或标志位里，Oral/Spotlight 常在 `p`）、arXiv 有无、引用区间等先做成过滤条件收窄候选集。

融合用 **RRF（Reciprocal Rank Fusion）**：`rrfFuse` 按各自排名倒数加权相加（`hybrid-core.mjs:631`），不要求 BM25 分数和余弦相似度同量纲。`recall50 = 0.6404` 是在内部检索基准上实测的召回指标，不是拍脑袋写的宣传数。

### 1.2 两个容易写错、但极影响体感的细节

- **`vec` 没加载时不能给向量路权重**：两段式离线加载时，向量分片晚于 BM25 核心到达。`vecWeight` 必须写成 `(qVec && vec) ? 1.0 : 0`（`hybrid-core.mjs:695`）。否则向量索引还是 `null` 时融合权重仍然分给向量路，排序会被拉歪。
- **纯意图筛选查询要走 `pureBrowse` 精确全量排序**：用户搜 `iclr oral` 或只点「NeurIPS + 2025 + Best Paper」时，意图解析会把 `iclr`、`oral` 从文本查询里剥离成结构化过滤条件，剩下的 `cleanText` 为空、BM25 也没有命中词。此时不能走「取 BM25 topK 再重排」（会把满足条件但没进粗排的论文漏掉），而要 `pureBrowse = !hasBm && !(qVec && vec) && hasFilter` 遍历全部满足条件的文档精确计数，默认排序从 `rel` 切到按引用 `cit`（`hybrid-core.mjs:714-723`）。

### 1.3 RAG 综述的诚实约束

- 云端 `/ask` 只把检索出的真实记录放进上下文（最多 16 条），提示词要求用 `[#k]` 编号引用，且 `k` 只能落在传入条数范围内；前端渲染时也只映射这次返回的真实文献。
- 云端失败、超时或额度耗尽时，降级返回 `mode: 'retrieve'` 并附代码统计生成的 `digest`。前端文案明确写清「本地统计综述（非大模型生成）」，绝不把模板拼接的统计段落伪装成 LLM 输出。

## 2. 零成本白嫖方案：Cloudflare Workers + Workers AI

### 2.1 为什么不用自己的服务器，也不用买 GPU

`wrangler.toml` 里只需要：

```toml
name = "bibliotheca-api"
workers_dev = false

routes = [
  { pattern = "biblio-api.hhxpoint.me", custom_domain = true }
]

[ai]
binding = "AI"
```

绑上 `[ai] binding = "AI"` 后，代码里直接 `await env.AI.run('@cf/baai/bge-m3', { text: [query] })` 和 `await env.AI.run('@cf/meta/llama-3.3-70b-instruct-fp8-fast', ...)`。模型跑在 Cloudflare 官方推理集群上：

- 不用买 GPU，不用维护推理服务进程；
- 不用申请第三方模型 API Key，密钥就是 Cloudflare 账号本身的绑定关系；
- 完全不依赖你自己的 VPS 或家里的机器——你自己的服务器关机、断网，这套云端照常运行。

### 2.2 免费额度账本（2026-12-30 查官方定价页核实）

Cloudflare Workers AI 的计量单位是 **Neurons**：

- **Free 套餐每天免费送 10,000 Neurons**，每天 **00:00 UTC（北京时间早上 8:00）** 重置。
- Free 套餐超出 10,000 Neurons 后**不会扣钱**，而是后续超额 AI 调用直接报错。所以只要不绑卡升级，白嫖是硬封顶、零账单风险的。
- Paid 套餐也是每天先送 10,000 Neurons，超出部分按 `$0.011 / 1,000 Neurons` 计费。10,000 Neurons 大约值 $0.11/天。

两个模型的消耗差了两个数量级，选型必须精打细算：

| 模型 | 用途 | 单价（每百万 tokens） | 实测/估算单次消耗 |
| --- | --- | --- | --- |
| `@cf/baai/bge-m3` | 查询向量化 | 1,075 Neurons（约 $0.012） | 一条查询十几个 token，约 0.03 Neurons，一天一万次都不到 300 Neurons |
| `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | RAG 综述 | 输入 26,668 / 输出 204,805 Neurons | 16 条上下文（输入约 2,000 tokens ≈ 53 Neurons）+ `max_tokens: 700`（输出 450–700 tokens ≈ 92–143 Neurons），单次约 145–200 Neurons |

结论：

- **向量查询几乎不要钱**，瓶颈不在额度，而在 50 子请求和缓存命中率。给 `/search` 结果加 `caches.default` 缓存（`Cache-Control: public, max-age=21600`，6 小时），热门查询第二次连 bge-m3 都不用调。
- **Llama 综述是大头**：每天 10,000 Neurons 大约够 **50–65 次综述**。代码里必须做三件事：① 上下文条数硬限制（16 条）；② `max_tokens: 700`、`temperature: 0.2` 控输出长度（输出 token 单价是输入的 7.7 倍）；③ 外层套 22s 超时 `Promise.race` 和失败降级，模型慢或报错就退回本地统计综述（`/ask` 结果也可缓存，`max-age=604800`）。
- Workers Free 普通请求本身每天 10 万次免费额度，对本站规模绰绰有余。

## 3. Workers Free 踩坑硬清单（每一条都踩过）

1. **`wrangler.toml` 里写 `[limits] cpu_ms = ...` 会直接部署失败**：报 code `100328`。免费套餐 CPU 时间上限由平台固定，不能靠配置调大，计算重就放到离线构建期做（例如 PCA 投影矩阵、概念向量、倒排索引全在 GitHub Actions 里提前算好，Worker 只读二进制做查表和点积）。
2. **单请求 50 个子请求（subrequest）上限**：
   - `/ask` 拉取摘要/上下文分片必须限总量（当前最多 16 条文献、最多 8 个 `ctx` 分片请求）。
   - 从 CDN/GitHub 拉静态文件用原生 `fetch(url, { cf: { cacheEverything: true, cacheTtl: ... } })`，**不要自己先 `caches.default.match` 再 `fetch` 再 `put`**——`cache.match` 和 `cache.put` 在计费里都算子请求，一套流程能让子请求数翻倍。
   - `caches.default.put` 的 Response **必须带 `Cache-Control` 头**，否则 Cloudflare 拒绝写入。
3. **同步代码里 `Date.now()` 是冻结的**：Workers 为了防止侧信道计时攻击，同一次同步执行期间 `Date.now()` 不前进。日志里 `searchMs: 0` 是正常现象，不代表没花时间；真实耗时要在客户端或外部脚本测。
4. **128 MB 内存墙，千万别把 95 个分片 JSON 全解析驻留**：主分片一个解压几十 MB。Worker 里做卡片水合时只抽需要的 `papers[row]` 行，用完释放分片引用；常驻缓存只放压缩 buffer 和一个小型 `cardCache`（LRU 600 条卡片）加索引 bundle。缓存键前缀（当前 `search5`）里要包含 `hydrateCount` 等影响响应结构的参数，改响应结构就升前缀，避免旧缓存污染。
5. **`/index/`、`/shard/` 代理必须白名单正则防目录穿越**：`/index/` 用 `^(?:manifest\.json|concepts\.json|pcaw\.bin|[a-z]+-\d+\.bin(?:\.gz)?|ctx\/\d+\.json)$` 严格匹配，不能写 `.*` 拼路径，否则 Worker 会变成任意 GitHub 文件代理。
6. **CORS 白名单 Origin**：`ALLOWED_ORIGINS` 只放主站域名（`https://hhxpoint.github.io` 及本地开发源）。非浏览器脚本（curl/Python urllib）没有 Origin 或被风控时，测试要带 `User-Agent: Mozilla/5.0`；Windows Python 控制台记得 `PYTHONIOENCODING=utf-8`、文件读写显式 `encoding='utf-8'`（默认 cp936 会毁中文）。

## 4. 慢网下的服务端水合与数据分发

国内访问 `cdn.jsdelivr.net`、`raw.githubusercontent.com` 直连经常被重置；GitHub Pages 直连下大文件也慢（本机实测 3MB 要 12 秒以上）。三层分发 + 服务端水合就是为了解决这个。

### 4.1 三层数据源优先级

1. **主站同源静态包**：主站构建时跑 `scripts/prepare-library-index.mjs`，把索引核心、`ctx`、卡片数据放进 `public/library-index/` 一起发到 `hhxpoint.github.io/library-index/`。浏览器和 Worker 拉同源 Pages 最稳。产物目录已 gitignore，不进 git 仓库。
2. **Worker 白名单流式代理**：`/index/*`、`/shard/*`、`/file/blogs.json` 由 Worker 代拉数据仓 pinned commit 的文件，避开浏览器直连 raw/jsDelivr 失败。
3. **jsDelivr / fastly / raw.githubusercontent**：境外网络下的兜底 CDN。所有数据拉取都 pin 在 40 位 commit SHA（`INDEX_REF` 与主站 `src/data/library/source.json` 的 `commit` 保持一致），更新数据索引才改 `INDEX_REF`，只改 Worker 代码不动数据时不用改。

### 4.2 `/search` 服务端水合卡片（`hydrateCount`）

早期做法：云端搜出 20 个 `(si, row)` 后，浏览器再去拉十几个年份分片 JSON 才能渲染标题和作者——20 次大文件请求直接拖垮首屏。

现在 `/search` 支持 `body.hydrateCount`（上限 24），Worker 在服务端已经加载好的压缩分片里直接抽行拼好 `cards` 数组返回：

- 分片内 `papers[row]` 与索引 `row` 的对应关系在 95 个分片、171,100 行全量校验过 **0 mismatch**；
- 前端优先直接渲染返回的 `j.cards`，用本地 `VENUES_META` 补会议简称和 CCF 等级，只有 `cards` 缺失时才回退本地 `hydrateHits`；
- 摘要完整版按需请求 `.abs.json`（优先走 `/shard/<v>/<y>.abs.json` 代理），拿不到再用卡片自带的 180 字摘要兜底。

## 5. 版本锚点与日常部署

- 当前索引 pin：`INDEX_REF = 0041ac4c9c5cc86da4d197ac8acf15bd79a07a7b`（`builtAt = 2026-12-30T07:21:43Z`）。数据仓每天 `daily.yml` 更新的是数据仓 `main`，**不会自动改动已 pin 的线上索引**；要升级索引需同步更新 Worker 的 `INDEX_REF` 和主站的 `source.json`（以及前端离线包构建输入），保证云端检索行号、离线包 `row`/`d` 映射和卡片分片严格对齐。
- `workers/library-api/src/hybrid-core.mjs` 改动后，先同步主站 `src/scripts/lib/hybrid-core.mjs` 并 `cmp` 验证一致。
- 部署命令（本机 Node 24 跑 wrangler）：

```bash
export PATH="/d/05-DevTools/node24:$PATH"
set -a; source ~/.config/hhxpoint/counter.env; set +a   # 注入 CLOUDFLARE_API_TOKEN / ACCOUNT_ID，不回显明文
cd ai-paper-library/workers/library-api
npx wrangler deploy
```

- 红线：不要开 `hhxpoint/library` 或任何同名仓库的 GitHub Pages（会抢占主站 `/library/` 路由，`gh api repos/hhxpoint/library/pages` 应保持 404）；不要碰同账号下 `hhxpoint-counter` Worker 和它的 D1 数据库。

## 6. 域名依赖关系与「域名到期怎么办」

必须分清楚三个域名的归属，不能混为一谈：

- **文献库网页本身**：`https://hhxpoint.github.io/library/`，托管在 GitHub Pages 的 `github.io` 域名下，**和 Namecheap 买的 `hhxpoint.me` 没有任何绑定关系**。`hhxpoint.me` 到期，这个网址照常打开。
- **本地离线兜底检索**：索引包、`cards.dat`、向量分片全在 `hhxpoint.github.io` 同源下，计算发生在访客自己的浏览器 Web Worker 里，也不依赖 `hhxpoint.me`。
- **云端增强 API**：`https://biblio-api.hhxpoint.me` 是 `hhxpoint.me` 的子域名（通过 Cloudflare Custom Domain 绑定到 `bibliotheca-api` Worker）。Worker 代码和数据都在 Cloudflare，**但入口域名所有权在 Namecheap**。如果 `hhxpoint.me` 到期未续费且过了宽限期被停用/释放：
  1. Cloudflare 上该域名的 DNS 解析和自定义域证书失效，`biblio-api.hhxpoint.me` 无法解析；
  2. 云端 `/search`（云端 bge-m3 + 混合排序 + 服务端水合）和 `/ask`（Llama 70B 综述）通过该地址全部不可达；
  3. 前端健康探测失败后徽标切到「云端不可用 / 本地离线兜底」，自动切到本地 BM25/向量/74 叶检索和本地统计综述。**文献库不会挂，只是失去云端增强和 70B 综述。**

`wrangler.toml` 目前 `workers_dev = false`，即没开 `bibliotheca-api.<账号>.workers.dev` 地址。就算打开 `workers_dev = true`，`workers.dev` 子域只依赖 Cloudflare 账号、不依赖 Namecheap 域名，但**中国大陆直连 `workers.dev` 长期不稳定/不通**，救不了国内访客的云端接口。

如果哪天真不想续费 `hhxpoint.me`，可选处理按推荐顺序：

1. **最省事：到期前续费**。主域名往往还挂着其他服务（如主域 OJ 站、邮箱 MX 记录等），为一年几十块丢失整条主域名资产不划算。
2. **换绑另一个还活着的域名**：在 Cloudflare 里给 `bibliotheca-api` 添加另一个已托管到 Cloudflare 的域名路由（如 `biblio.example.com`），改主站前端 `API_BASE` 指向新地址重新部署即可，Worker 代码一行不用改。
3. **什么都不做**：接受云端不可用，文献库自动退化为纯本地离线检索站，核心数据与检索质量仍在，只是没有 70B 大模型综述和云端算力加速。
