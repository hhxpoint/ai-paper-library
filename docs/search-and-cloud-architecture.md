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
2. **提前挂一个永久免费的备用域名做双入口**（推荐，做法见下 6.1–6.3）：主域名在的时候正常用，到期不续费后前端自动切到免费域名，云端增强不中断。
3. **什么都不做**：接受云端不可用，文献库自动退化为纯本地离线检索站，核心数据与检索质量仍在，只是没有 70B 大模型综述和云端算力加速。

### 6.1 免费域名渠道选型（2026-12-30 实测核实）

别再看 2020 年前的 Freenom（`.tk` / `.ml`）教程，早已停运回收。当前还能免费用、且支持改 NS 托管到 Cloudflare 的：

| 渠道 | 域名形态 | 费用与续期 | 审核/难度 | 关键限制 |
| --- | --- | --- | --- | --- |
| **EU.org**（`nic.eu.org`） | `xxx.cn.eu.org`（推荐）或 `xxx.eu.org` | **0 元，无年费，不用每年点续期** | 先建联系人 Handle 邮箱验证；域名人工审核，几天到 1–4 周 | **官方明确拒收 Gmail 验证邮件**（`gmail.com` 会判 spam）；根域 `eu.org` 直申按 `top-policy.html` 非扩张原则优先让位给 `CN.eu.org` 等国家子域 |
| **DigitalPlat**（`dashboard.digitalplat.org`） | `xxx.dpdns.org`、`xxx.qzz.io` | 首年 0 元，**必须在到期前 180 天内后台免费续期 365 天**，漏点回收 | GitHub OAuth 或邮箱注册；`.dpdns.org` 注册快 | `dash.domain.digitalplat.org` 已 308 跳转到 `dashboard.digitalplat.org`；避开 Cloudflare 识别不了的 `.qd.je` 和可能收首笔买断费的 `.us.kg` / `.xx.kg`；非 GitHub 邮箱注册强制要求手机号 + 完整街道/邮编地址和 Turnstile |
| **Cloudflare `workers.dev`** | `bibliotheca-api.<账号>.workers.dev` | 永久免费，跟着 Cloudflare 账号走 | 改 `workers_dev = true` 即开 | 中国大陆直连 `workers.dev` DNS 污染/不稳，只能当海外备胎 |

EU.org 官方原文依据（直接看 `https://nic.eu.org/` 的 `register.html`、`policy.html`、`top-policy.html`）：

- 建联系人页 `https://nic.eu.org/arf/en/contact/create/` 明文警告：`gmail.com refuses contact validation emails from EU.org as 'spam'... Don't use Gmail addresses here`。必须用 QQ 邮箱、163、Outlook 等非 Gmail 邮箱。
- `top-policy.html`：如果申请直接落在 `EU.org` 根下、而放在已有子域（如 `CN.eu.org`）下也能满足需求，管理员有权直接拒掉根下申请。所以国内个人项目首选 `xxx.cn.eu.org`，别硬刚 `xxx.eu.org`。
- 建议表单里勾上 `Private (not shown in the public Whois)`，地址不对外公开。
- 联系人验证邮件点完后页面显示 `Your contact handle is now valid`，只是**联系人 Handle 可用**（形如 `XXXX-FREE`），此时**域名还没申请**，必须再登录 `/arf/en/` 进 `New Domain` 提交域名申请。

### 6.2 EU.org 域名申请实操细节（一次过自动 DNS 预检）

顺序很重要：**先在 Cloudflare 建 Zone 拿 NS，再填 EU.org 申请表**，因为提交时官方服务器会实时查询你填的 NS 是否已对目标域名应答。

1. **Cloudflare 建免费 Zone**：通过 API `POST /zones`（或后台 Add site），参数用 `plan: { id: "0feeeeeeeeeeeeeeeeeeeeeeeeeeeeee" }`（Free Website，$0）、`jump_start: False`、`type: "full"`、`account.id` 填本账号。认证可用本地 `~/.config/hhxpoint/counter.env` 里的 `CLOUDFLARE_EMAIL` + `CLOUDFLARE_API_KEY`（Header `X-Auth-Email` / `X-Auth-Key`，不要回显明文）。
2. **坑：Cloudflare 的 NS 是按 Zone 分配的，不是一个账号固定一对！** 本次实测同一个账号下：
   - `biblio-hhxpoint.cn.eu.org` 分到 `bart.ns.cloudflare.com` 和 `rosa.ns.cloudflare.com`；
   - `biblio-hhxpoint.dpdns.org` 分到 `maria.ns.cloudflare.com` 和 `noel.ns.cloudflare.com`。
   必须从刚建的那个 Zone 的 `name_servers` 字段里读这一对，别拿别的域名的 NS 填上去。
3. **EU.org `New Domain` 表单字段**（`/arf/en/domain/new/`，POST 同地址）：
   - `fqdn`：完整域名含父域，填 `biblio-hhxpoint.cn.eu.org`（不是只填前缀）。
   - `level`（单选「Check for correctness of」）：选 **value=`3`**，即 `server names + replies on SOA + replies on NS (recommended)`。
   - `f1`、`f2`：填 NS 完整主机名（`bart.ns.cloudflare.com`、`rosa.ns.cloudflare.com`）。
   - `i1`、`i2`：**留空**。表单说明只有 glue 记录（NS 主机名落在被申域名内部，如 `ns1.你的域名`）才需要手填 IP；Cloudflare 的 `ns.cloudflare.com` 是外部域名，填了反而画蛇添足。
   - `th`（管理联系人 Handle）：自动带当前登录 Handle；`private` 勾上。
   - 页面没有额外验证码，说明「Requesting domain from EU.org implies that you accept the domain policy」，点 `Submit`。
4. **提交后页面即时跑检查**：逐项打印每台 NS 的 IPv4/IPv6 地址、查 SOA serial 是否一致、查 NS 记录是否 `ok`。全部通过后输出 `No error, storing for validation...` 和 `Saved as request <请求号>`。
5. 本次实测提交成功（2026-12-30）：`biblio-hhxpoint.cn.eu.org`，请求号 `20261230134618-arf-46196`，12 个 NS IP 的 SOA serial 完全一致、NS 全 `ok`。Cloudflare Zone ID `a0306de4276783e1c70af95db0f3c643`，`pending` 状态，DNSSEC 已确认 `disabled`（保持关闭；若以后开 DNSSEC 必须同步到注册处加 DS 记录，否则整条解析链会断）。

### 6.3 多域名同时挂一个 Worker 与前端自动切换（审核通过后实施的方案）

思路：不等到期才换域名，而是**主域名和免费备用域名同时绑在同一个 `bibliotheca-api` Worker 上**，前端自动挑通的用。

1. **Worker 绑定**（`workers/library-api/wrangler.toml`）：`routes` 数组写多条 `custom_domain = true`：

```toml
routes = [
  { pattern = "biblio-api.hhxpoint.me", custom_domain = true },
  { pattern = "biblio-hhxpoint.cn.eu.org", custom_domain = true }
]
```

   - 前提：免费域名 Zone 状态已在 Cloudflare 变为 `Active`（NS 在注册处生效后自动变，也可在 CF 后台点 Check nameservers）。
   - **Worker 业务代码不用改**：CORS 校验的是浏览器 `Origin` 请求头（`https://hhxpoint.github.io` 在 `ALLOWED_ORIGINS` 白名单里），跟 API 自身的访问域名无关；`/search` 缓存键用的是固定内部域名（`https://biblio-internal.cache/search5/...`），两个入口共享同一份缓存，不会翻倍消耗 bge-m3 Neurons。
   - 改 `wrangler.toml` 的 `routes` 不会改动 `INDEX_REF`，数据 pin 保持不变。

2. **前端多 API 地址故障转移（当前未上线，待免费域名审核通过后实现）**：把 `src/scripts/library.ts` 的单一 `API_BASE` 改为 `API_BASES = ['https://biblio-api.hhxpoint.me', 'https://biblio-hhxpoint.cn.eu.org']`：
   - 会话内维护「当前优选 base」：首次健康检查谁通用谁（优先主域名），缓存到 `sessionStorage`。
   - `/search`、`/ask` 请求遇到网络层错误（DNS 解析失败、连接拒绝）或 5xx/超时时，**在降级本地离线检索之前先遍历下一个 `API_BASE` 重试一次**；`/health` 探测失败同理。
   - 只有全部远端 API 地址都不可达时，才切徽标为「本地离线兜底」并走本地 Worker。这样 `hhxpoint.me` 到期失效时，访客无感切到 `biblio-hhxpoint.cn.eu.org`。

3. **安全提醒**：免费域名虽然免续费，但最终控制权在上级注册项目手里。不要把唯一入口押在一个免费二级域名上；保持「主域名 + 免费备用域名 + 本地离线兜底」三层结构，并留意 DigitalPlat 类域名的年度续期窗口（EU.org 无年度续期要求）。
