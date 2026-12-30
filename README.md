# ai-paper-library · Bibliotheca 顶会文献库数据仓

为个人站 [hhxpoint.github.io/library/](https://hhxpoint.github.io/library/) 提供全量顶会正式录用论文元数据、奖项标签、PDF 直链、按需摘要侧车与 BibTeX/CSV 导出，并由 GitHub Actions 每日自动增量检索更新。

检索算法、`workers/library-api` 云端混合检索 + Workers AI 免费额度账本、Workers Free 踩坑与域名依赖关系见 [docs/search-and-cloud-architecture.md](docs/search-and-cloud-architecture.md)。

## 覆盖范围与口径

15 个会议（配置见 `config/venues.json`，CCF 等级对应第七版）：

- 机器学习与综合：NeurIPS、ICML、ICLR
- 计算机视觉：CVPR、ICCV、ECCV
- 自然语言处理：ACL、EMNLP、NAACL
- 综合人工智能：AAAI、IJCAI
- 数据挖掘 / 数据库 / 多媒体 / 图形学：KDD、WWW (The Web Conference)、ACM MM、SIGGRAPH

严格口径（不编造标签）：

1. **只收正式录用论文**。PaperCopilot（`ai-paper-lists` 社区列表）来源严格按 status/track 白名单过滤，拒绝 `Reject` / `Desk Reject` / `Withdraw` / `Workshop` / `Findings`（混在 ICLR track 字段里时）。ICLR 2017–2018 官方虚拟日程或列表里标 `Workshop` 的投稿一律剔除。
2. **主轨道与特殊轨道区分**。缺省 `tr` 字段表示主轨道；Findings、Industry Track、Demo Track、IJCAI 专题轨道（AI and Social Good、AI4Tech、Survey Track 等）、KDD Applied Data Science / Datasets & Benchmarks / AI for Sciences / Blue Sky Ideas 等如实写入 `tr`（SIGGRAPH Technical Paper / TOG Paper 属于正会主轨道，写入 `pr` 而 `tr` 缺省），前端提供「仅主轨道」开关。ACL 系列排除 SRW、Tutorials、Front Matter；IJCAI 排除 Sister Conferences Best Papers（转载获奖论文，不属于本届新录用）、Journal Track、Doctoral Consortium、Workshop、Tutorial。
3. **奖项只精确挂靠已有基线，绝不凭奖项凭空建条目**。来源包括：
   - ACL Anthology XML 原生 `<award>` 标签；
   - 官方 `/{prefix}/{year}/awards_detail` 页与 ICLR 官方博客 WP API（Outstanding Paper / Honorable Mention）；
   - Jeff Huang best-paper 汇编表（仅按规范化标题精确匹配基线，补 `Best Paper`）；
   - CVPR 官方 Best Papers 新闻页（Best Paper / Best Student Paper / Honorable Mention / Best Student Paper Honorable Mention）。
   - CVPR/ICCV 的 Highlight 属于报告/入选等级，写入 `p = "Highlight"`，不混进奖项数组 `aw`。
   - ICLR 2017–2023 的 `Notable Top 5%` / `Top 5%` 归一为 `p = "Spotlight"` + `pr = "Notable Top 5%"`，`Top 25%` 保留为 `Poster` + `pr = "Notable Top 25%"`。
4. **PDF 优先级永不降级**：官方 proceedings 直链（CVF `openaccess.thecvf.com`、NeurIPS `-Paper-Conference.pdf`、PMLR `raw.githubusercontent.com/mlresearch/...`、ACL Anthology `.pdf`、ECVA、IJCAI、AAAI OJS 等）优先级 3 > 一般 PDF / ACM `dl.acm.org/doi/pdf` 优先级 2 > OpenReview PDF 优先级 1。OpenReview 补充摘要/链接时不会把官方 PDF 覆盖成 OpenReview PDF。
5. **PDF 直链诚实原则**：ACM DL / OpenReview 等站点首次点击可能需要浏览器人机验证（Cloudflare / Anubis），属目标站行为；拿不到可靠直链 PDF 的记录不伪造 `pdf` 字段，只保留真实 `url` / `doi` / `prj` / `or`。虚拟日程 slug（如 `2025-Oral--...`）拼出的假 OpenReview `id` 一律在格式化时剔除。
6. **arXiv 直读映射（`ax`）精确可核验**：双路核验——首次大批量构建读取公开全量 arXiv 元数据快照（`librarian-bots/arxiv-metadata-snapshot` Parquet，远程只读 `id/title/doi` 三列，离线建索引）按精确标题匹配并用 arXiv 自身登记的出版方 DOI 做唯一桥接；日常增量与少量补漏走 OpenAlex 批量接口（DOI 批查、路径型落地页批查、引号标题短语 OR 批查）。每条标题匹配必须满足 `strict_title_key` 完全相等（先做 TeX 希腊字母/数学符号转 Unicode、去 `$` 与宏，再 NFKC 归一、保留 Unicode 字母数字、去标点空格）；同名多个 arXiv 候选按与发表年份最小距离消歧（≤3 年且唯一最近才采纳），无法唯一确定宁可不配。结果持久化在 `cache/arxiv_map.json`；瞬时网络/HTTP/额度 429 失败不写负缓存，确认 HTTP 200 未命中的负缓存对近两年新论文只保留 2 天 TTL，其余 21 天。OpenAlex 对无 key 请求按出口 IP 共享每日免费额度，批量补查可走 `ARXIV_MAP_PROXY`（未设时回退 `PAPER_PROXY`）代理出口；GitHub Actions 上 `PAPER_PROXY` 为空则直连，利用 Runner 独立 IP 的每日额度处理少量增量。

## 数据目录与 Schema

```
config/venues.json            会议配置、年份列表、minYearCount / minTotal 防崩塌阈值
cache/aaai/<Y>.json           AAAI OJS 年度 Crossref 缓存（入 git）
cache/title_doi.json          KDD/WWW/ACMMM 标题精确匹配 Crossref DOI 缓存（入 git，增量复用）
cache/arxiv_map.json          OpenAlex 精确核验的标题键 → arXiv ID 映射缓存（入 git，增量复用）
data/manifest.json            全库与分会议统计、年份覆盖、失败分片、构建信息、generatedAt
data/featured.json            每会每年最多 3 篇 Best/Outstanding 代表作
data/shards/<v>/<y>.json      {"v","y","n","papers":[...]} 紧凑分片（入 git）
data/shards/<v>/<y>.abs.json  {"<paperId>":{"ab":"...","aff":"..."}} 摘要侧车（按需拉取）
data/exports/<v>.bib          每会全量 BibTeX（含 DOI/URL）
data/exports/<v>.csv          每会全量 CSV
```

单条 `papers[i]` 字段：

| 字段 | 含义 |
| --- | --- |
| `i` | 稳定 ID：`{venue}-{year}-{sha1[:10]}`（基于规范化标题） |
| `t` | 清洗后的纯文本标题（剥除 HTML/XML 标签） |
| `a` | 作者字符串，`; ` 分隔 |
| `p` | 报告类型：`Oral` / `Spotlight` / `Highlight` / `Long` / `Short` / `Poster` / `Main` / `Findings` / `Demo` |
| `pr` | 原始补充说明（如 `Notable Top 5%`、`Talk`；`Accept (...)` 不写入） |
| `tr` | 轨道（缺省为主轨道；如 `Findings`、`Industry Track`、`Applied Data Science`） |
| `area` | 领域/研究方向（仅部分来源保留，≤70 字符） |
| `aw` | 奖项标签数组（`Best Paper`、`Best Student Paper`、`Outstanding Paper`、`Honorable Mention`、`Best Student Paper Honorable Mention`、`Best Paper Runner-up`、`Test of Time` 等） |
| `pdf` / `url` | 出版方 PDF 直链 / 官方论文主页 |
| `ax` | 经标题完全相等与年份消歧核验的裸 arXiv ID（如 `1706.03762` 或 `cs/0701001`）；前端优先用 `https://arxiv.org/pdf/{ax}` 直读/下载，未匹配则不写此字段 |
| `doi` | 裸 DOI（不带 `https://doi.org/` 前缀） |
| `or` | OpenReview forum URL（仅当与 `url` 不同时写入） |
| `prj` | 项目页 URL（如有） |

## 每日自动更新

`.github/workflows/daily.yml`：每天 UTC `02:37`（北京时间 10:37）定时运行，也支持 `workflow_dispatch` 手动指定 `venues` 局部刷新或跳过 Crossref 补 DOI。

流程：`pytest` 离线测试 → `PAPER_PROXY="" python -u -m scripts.build --jobs 6` → `git add data cache`（绝不用 `git add -A`）→ `[skip ci]` 提交推送（含 rebase + 有限重试）。退出码 `0`（全部通过）和 `2`（部分分片触发守卫保留旧缓存）都会提交已成功的分片与更新后的 `failedShards`；仅非 `0/2` 的致命错误阻止提交。

**防崩塌守卫**：任何 `venue-year` 抓取结果若为空、低于 `minYearCount`、非当年分片数量跌到上一版 72% 以下，或可用链接比例低于 85%，拒绝覆盖旧分片；沿用旧缓存并在 `manifest.json` 标记 `status: "stale_cache"`、写入 `failedShards`，进程以退出码 `2` 结束（Action 仍提交未受损的新分片并保留失败年份旧缓存，不提交损坏数据）。全量运行时若某会总量低于 `minTotal` 同样返回退出码 `2`。

主站通过固定 commit SHA 定时同步快照，保证页面引用的数据永远自洽。

## 本地运行

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q                      # 全离线测试（使用 tests/fixtures/，不触网）
python -u -m scripts.build --jobs 6             # 全量构建（本机若存在 7897 代理会自动使用）
python -u -m scripts.build --venues iclr,acl --years 2025 --skip-doi-fill
# 跳过 OpenAlex arXiv 映射可加 --skip-arxiv
```

网络说明：`PAPER_PROXY` 环境变量可强制指定代理（如 `http://127.0.0.1:7897`）；`PAPER_PROXY=""` 强制直连（GitHub Actions 默认直连）。本机 `.cache/http/` 为磁盘响应缓存（gitignored），拉取失败可回退未过期/陈旧缓存。

## 数据来源与版权归属

- 论文元数据、标题、作者、摘要、奖项名称版权归原出版方与作者所有，本仓库仅汇编索引与链接。
- ACL Anthology XML：CC BY 4.0（https://aclanthology.org/）。
- NeurIPS / PMLR (ICML) / CVF OpenAccess / ECCV ECVA / IJCAI 官方 proceedings 公开目录页与官方虚拟日程 JSON。
- AAAI OJS 公开 API 与 Crossref REST API（仅按规范化标题完全一致才采信 DOI）。
- PaperCopilot `ai-paper-lists` 社区聚合列表（仅作已录用状态补充与早期摘要补充）。
- Jeff Huang `best_paper_awards` 汇编（仅作 Best Paper 精确标题匹配参考）。

## 踩坑记录（工程经验沉淀）

1. **GitHub 大文件下载不要走 `api.github.com/contents`**：未认证限流仅 60 次/小时，全量 75+ 个 XML/JSON 必触发限流假死。应走 `raw.githubusercontent.com` CDN（LFS 指针回退 `media.githubusercontent.com/media/...`），API 仅作最后兜底。
2. **ACL Anthology Findings 归属**：volume id `naacl` 包含子串 `acl`，朴素 `in` 匹配会把 NAACL Findings 混进 ACL。必须用左右非字母边界正则 `(?<![a-z])acl(?![a-z])` 匹配 volume id 或 booktitle。EMNLP 主卷 id 为 `main`（不是 `long`），需显式映射为主轨道 `tr=None`。
3. **解析器性能与超时**：8–20 MB 会议目录页禁用 BeautifulSoup `html.parser`（极慢），统一 `lxml.html`；`requests` 的 `read timeout` 不是总下载超时，必须 `stream=True` 配合 `time.monotonic()` 墙钟硬 `deadline` 分段读。
4. **NeurIPS PDF 推导**：官方摘要页链接后缀可能是 `-Abstract.html` 或 `-Abstract-Conference.html`，生成 PDF 时必须同时替换后缀为 `.pdf`（`-Paper-Conference.pdf`），不能只做中间词替换。Creative AI track 链接后缀为 `-Abstract-Creative_AI_Track.html`，靠严格正则 `-Abstract(?:-Conference)?\.html$` 排除。
5. **IJCAI HTML 嵌套 section**：`Main Track` 的论文列表项放在嵌套的学科方向 `<section class="section">` 内，顶层遍历须跳过有 `.section` 祖先的嵌套 section 再统一收 `.//li.paper_wrapper`，否则会把学科名误标为特殊轨道 `tr`。
6. **正则源码编辑转义**：在 Bash heredoc 非 raw Python 字符串里写 `\b` 会变成控制字符 `\x08` 写进源码且静默失配。正则修改一律用编辑器或 `r'...'` 原始字符串脚本文件。
7. **Crossref 429 假阴性缓存污染（重大教训）**：并发 10 路 `query.bibliographic` 会把共享代理出口 IP 打进 429（空响应体 JSON 解析报错）。若 `except Exception` 后返回 `None` 并写 `self.data[k] = {}`，瞬时失败会被永久当成「查无此文」缓存。修复：`_lookup_one` 返回 `(key, value, completed)`，`completed=False` 绝不写入缓存；未命中显式写 `{"miss": true}`，旧 `{}` 条目自动重查；ACM 系强制加 `filter=prefix:10.1145` 并降为 4 并发 `prefer="direct"`。本机共享代理补 DOI 不可靠，批量补 DOI 放到 GitHub Actions 干净直连 IP 执行；本地 `--skip-doi-fill` 仅做本地正命中缓存回填（`max_new_per_run=0`）零网络请求。
8. **DBLP 网页抓取不可用**：DBLP 对自动化请求返回 HTTP 202 Anubis 人机验证 HTML，不能当 JSON/CSV 数据源直连，补 DOI 走 Crossref API 官方接口。
9. **SIGGRAPH PaperCopilot 行缺 `site` 只有 `url_paper`（另注：`status=Poster` 行为跨海报场次重复条目，只收 `Technical Paper` / `TOG Paper`；KDD 2026 从官网 `/papers/` 内嵌 `cycle*Papers` 双轮数组解析，共 1408 篇全带 DOI）**：导致 `url` 全空被 `has_link >= 0.95` 守卫整批拒收。`pc_record_from_row` 用 `site or openreview or url_paper` 兜底真实会议日程链接，先保证有真实主页可追溯，DOI/PDF 由后续 Crossref 缓存补齐。
10. **PMLR PDF 真实托管域名**：ICML PMLR 论文 PDF 托管在 `raw.githubusercontent.com/mlresearch/vXXX/main/assets/...pdf` 而非 `proceedings.mlr.press` 子路径，推导时必须替换正确主机。
11. **Workers Free 不能配 `cpu_ms` 且单请求限 50 子请求**：`wrangler.toml` 写 `[limits] cpu_ms` 报 code `100328`；重活（PCA 投影、倒排、概念向量）全放离线构建期。拉 CDN 文件用原生 `fetch(url, { cf: { cacheEverything: true } })`，别用内部 `caches.default.match` + `fetch` + `put` 把子请求翻倍；`cache.put` 必须带 `Cache-Control`；同步执行 `Date.now()` 冻结，日志 `searchMs:0` 正常。
12. **Workers AI 免费额度大头在 LLM 输出 token**：每天免费 10,000 Neurons（北京时间早 8 点重置，Free 超额只报错不扣钱）。`bge-m3` 查询编码几乎不耗额度且 `/search` 有 6 小时缓存；Llama 70B 综述输出单价约为输入 7.7 倍，必须限制上下文条数（≤16 条）、`max_tokens: 700` 并套 22s 超时降级，失败时返回代码统计摘要并明确标注「非大模型生成」。
13. **向量未加载与纯意图筛选的排序守卫**：两段式加载时 `vecWeight` 必须按 `(qVec && vec)` 判断，否则向量包未到时权重仍分给空向量；`iclr oral` 这类意图词剥离后 `cleanText` 为空的纯筛选查询必须走全量 `pureBrowse`（默认按引用排序），不能走 BM25 topK 截断漏掉满足条件的文献。`workers/library-api/src/hybrid-core.mjs` 与主站同名文件必须字节一致。
14. **永久免费备用域名防主域名到期断档**（详见 `docs/search-and-cloud-architecture.md` 第 6 节）：EU.org 的 `xxx.cn.eu.org` 0 元无年费，但官方拒收 Gmail 验证邮件、直申根域 `eu.org` 易被国家子域非扩张政策拒掉；DigitalPlat `dpdns.org` 免费但要每 365 天续期（提前 180 天窗口内）。**先在 Cloudflare 建 $0 Free Zone 拿 NS 再填注册表**——Cloudflare NS 按 Zone 分配不是按账号固定一对；EU.org 表单 `level=3` 勾推荐档，`f1/f2` 填 NS 域名、`i1/i2`（glue IP）留空即可一次过自动 DNS 预检。多域名用 `routes` 同时绑到同一 Worker，CORS 与内部缓存键无需改，前端在本地兜底前先做多 `API_BASE` 故障切换。
