# ai8-openai-proxy

面向 `ai8.rcouyi.com`（欧亿AI-8.0 Pro）的超轻量 **Rust** OpenAI 兼容反向代理，最终采用 `FROM scratch` 静态镜像（约 **8–12 MB**，空闲内存约 **5–10 MB**），适合部署在 VPS 上接入 Magpie / New API / Chatbox / Cherry Studio 等客户端。

## 特性

- **极简静态 Rust 二进制**：`axum 0.8` + `reqwest 0.12 (rustls-tls-webpki-roots)` + `tokio`，无 OpenSSL 依赖，`FROM scratch` 非 root（`65532`）运行。
- **内置 Web 控制面板 `/admin`**：单文件内嵌（`src/web/admin.html`，零外部 CDN / 字体 / Node 构建），响应式布局、自动浅色/深色模式，用户名 + 密码登录（HttpOnly Cookie 会话）。
- **OpenAI 兼容接口**：
  - `GET /healthz`（免鉴权存活探针）
  - `GET /v1/models`（实时缓存 `/chat/tmpl` 模型列表）
  - `POST /v1/chat/completions`（流式 `stream: true` + 非流式 `stream: false`）
  - `POST /admin/token`（独立 `ADMIN_KEY` 鉴权，热更新上游 Token 并落盘校验，供油猴脚本使用）
  - `GET /admin/status`（独立 `ADMIN_KEY` 鉴权，查看 Token 存活、余额、会话池统计、模型缓存）
- **智能上下文会话复用（`SESSION_MODE=reuse`，默认）**：
  - 按 `SHA-256` 消息摘要（不驻留 base64 原文，省内存）做**前缀匹配 LRU 会话池**。
  - **正常续聊**：前缀完全一致 → 直接复用原 `sessionId`，只发送最后一条 `user` 消息及其附件，原生保留上游上下文，**不重复上传历史图片/文件**。
  - **编辑/重试/切换模型/多并发**：自动创建新会话并拼接历史上下文，互不串话。
  - 支持通过请求头 `X-Session-Key` 或 OpenAI `user` 字段做会话隔离；作用域始终以已鉴权身份的**不可变 ID** 为前缀（`key:default`、`key:<API Key UUID>` 或 `web-test`），可选追加 `|` + 调用方作用域。密钥名称只用于展示与请求日志，重命名或删除后重建同名密钥都不会继承其他凭据的池化会话。
  - 超时或超出 `MAX_SESSIONS` 自动在上游删除回收，避免网页端堆满垃圾会话。
- **多模态图片 & 文件输入**：
  - `image_url`（支持 `data:` base64 和 `http(s)://` 外链，内置 SSRF 私网 IP 与重定向校验）
  - `file`（OpenAI Chat Completions 官方格式：`filename` + `file_data` 或 `file_url`，兼容裸 base64 自动补 `data:<mime>;base64,`）
  - 兼容 `input_image`、`input_file`、`file_url` 等常见变体。
- **推理/思考参数映射**：自动读取模型 `capabilities`，支持透传 `reasoning_effort`（如 `none` / `low` / `medium` / `high`）。
- **自动发现上游信息**：`AUTO_DISCOVER_UPSTREAM=true`（默认）时启动异步尝试从 `SITE_URL` 入口 JS 更新 `API_BASE_URL` 与 `X-APP-VERSION`，失败回退环境变量；注意发现成功时会**覆盖** `API_BASE_URL` / `APP_VERSION`，需要固定值请设为 `false`。
- **附件 SSRF 防护**：默认拒绝 loopback / 私网 / 链路本地 / CGNAT / 组播 / 文档网段及 IPv4-mapped IPv6（如 `::ffff:127.0.0.1`），每一跳重定向都重新解析，并通过 `resolve_to_addrs` 将 DNS 绑定到校验后的地址（防止 DNS Rebinding TOCTOU）；禁用环境代理，只有显式设置 `ALLOW_PRIVATE_URLS=true` 才放行私网。
- **动态运行设置 + 命名 API Key**：在面板中热更新会话模式/上限/TTL、模型缓存 TTL 等，持久化到 `SETTINGS_FILE`；支持多把命名 API Key（`default` 为 `.env` `PROXY_API_KEY` 只读内置密钥）。
- **请求日志与在线测试**：环形缓冲默认保留最近 1000 条请求元数据（**不保存对话内容、Prompt 与附件数据**），并默认持久化到 `/data/request_logs.json`，重启/更新不丢失；含 TTFT、Tokens、实际/估算花费与会话复用统计；面板内置多轮 Playground 便于验证。

## Web 控制面板 `/admin`

- 访问 `https://your-proxy.example.com/admin`，使用 `WEB_USERNAME`（默认 `admin`）与 `WEB_PASSWORD` 登录。
- **首次启动**：`AUTH_FILE`（默认 `/data/auth.json`）不存在时必须设置 `WEB_PASSWORD`；启动后用户名 + 密码哈希（PBKDF2-HMAC-SHA256，随机盐，10 万次迭代，文件权限 `0600`，原子写入）持久化到 `AUTH_FILE`，之后修改 `WEB_PASSWORD` 环境变量不再覆盖已持久化密码，请在面板「日志与设置 → 账户与密码」中修改用户名或密码（可只填当前密码 + 新用户名来仅改用户名）。
- **登录保护**：Cookie `ai8_session`（`HttpOnly; SameSite=Lax; Path=/admin`，HTTPS 反代下附加 `Secure`）；同一 IP 5 分钟内连续失败 10 次返回 `429`（并发 PBKDF2 校验限制为 4 个，超出时立即 `429` 不排队；失败额度在哈希计算前原子预占，且校验许可随哈希任务持有到 PBKDF2 真正结束，客户端断开也不会提前释放；`/admin/api/login` 与 `/admin/api/password` 请求体上限 4 KiB）；`TRUST_PROXY=false` 时只使用 TCP 对端 IP，为 `true` 时才严格解析 `X-Forwarded-For` / `X-Real-IP`；修改用户名或密码都会递增凭据代数并注销其他全部会话，当前浏览器换发新的会话 Cookie，进行中的旧登录无法创建会话。
- **CSRF 防护**：`/admin/api/*` 的 `POST` / `PUT` / `PATCH` / `DELETE` 在携带 `Origin` 时，必须可读且格式合法；规范化 `(scheme, host, 有效端口)` 后与 `Host`（`TRUST_PROXY=true` 时优先首个合法 `X-Forwarded-Host`；仅在该模式下按合法 `X-Forwarded-Proto` 取得 scheme，否则按二进制自身明文 HTTP 监听严格期望 `http`，直连时 `https` Origin 一律拒绝）完全一致，否则返回 `403`（不可读 / 重复 / 畸形 `Origin` 同样拒绝，不会当作缺失）。
- **边界校验**：环境变量与 `PUT /admin/api/settings` 共用同一组上限常量——`MAX_SESSIONS` 1–4096、`SESSION_TTL_SECS` 0–2592000（0 永不过期）、`MODEL_CACHE_TTL_SECS` 1–86400；`.env` 中越界值会被夹紧到合法范围。
- **面板功能（6 个标签页）**：
  1. **概览**：版本、Token 状态/最近检查、余额、API Base URL、上游版本、会话池与缓存模型数、请求汇总 KPI、Tampermonkey 同步地址提示。
  2. **Token 与密钥**：粘贴并热更新上游 `auth.token`（保存后立即落盘并校验）；创建/启用/禁用/删除命名 API Key；完整 Key 仅通过已鉴权管理接口返回，界面默认掩码显示，可显示/复制。
  3. **模型列表**：来自 `/chat/tmpl` 缓存，展示积分价格、图片/文件/思考能力与推理档位，支持搜索、强制刷新、一键带入在线测试。
  4. **会话池**：查看会话 ID、模型、作用域、轮次、空闲时间、是否使用中；支持删除单个空闲会话（同时在上游删除）与清空全部空闲会话。
  5. **在线测试（Playground）**：多轮对话（记录密钥名 `web-test`），可选模型 / 推理档位 / 系统提示词 / 流式 / 联网搜索，通过 FileReader 以 data URI 附加图片或文件；每条回复展示 TTFT、总耗时、会话命中/未命中、Tokens、花费遥测标签。
  6. **日志与设置**：按模型 / 密钥名 / 状态筛选最近 `REQUEST_LOG_MAX_ENTRIES`（默认 1000）条请求日志与汇总；修改动态运行设置（含**热更新上游代理与连通性测试**）并立即生效；修改登录用户名 / 密码（可单独修改用户名或密码，也可同时修改）与退出登录。
- **上游代理配置**：面板提供结构化表单——协议下拉框（直连 / SOCKS5H / SOCKS5 / HTTP / HTTPS）、IP 或域名、端口、可选账号与密码。账号密码中的 `@`、`:`、`/`、`#`、`?` 等特殊字符由服务端自动做 URL 编码，无需手动转义；已保存密码不会通过任何 API 返回，留空即保持不变（更换地址、端口或用户名时必须重新输入或勾选清除）。`.env` 的 `UPSTREAM_PROXY` 仍完全兼容，可直接填写完整代理 URL。
- **管理 API（除 login 外均需 `ai8_session` Cookie，无通配 CORS）**：
  - `POST /admin/api/login`、`POST /admin/api/logout`、`GET /admin/api/me`
  - `POST /admin/api/password`
  - `GET /admin/api/overview`、`POST /admin/api/token`、`POST /admin/api/token/check`
  - `GET /admin/api/models?refresh=true|false`
  - `GET /admin/api/sessions`、`DELETE /admin/api/sessions/{id}`、`DELETE /admin/api/sessions`
  - `POST /admin/api/test-chat`（OpenAI Chat Completions 请求体；非流式通过 `X-AI8-*` 响应头回传遥测，流式在 `[DONE]` 前额外发送 `event: ai8_meta` 事件，保持 OpenAI SSE chunk 纯净）
  - `GET/POST /admin/api/keys`、`PATCH/DELETE /admin/api/keys/{id}`
  - `GET/PUT /admin/api/settings`、`POST /admin/api/proxy/test`
  - `GET/DELETE /admin/api/logs`（支持 `?model=&key_name=&status=`，返回 `{summary, logs}` 按时间倒序）
- 旧的 `ADMIN_KEY` 接口 `POST /admin/token`、`GET /admin/status` 保持兼容不变。

## 命名 API Key（多 Key 鉴权）

- `.env` 中的 `PROXY_API_KEY` 作为内置只读密钥，名称为 `default`，使用常量时间比较。
- 面板可创建自定义命名密钥（如 `magpie`、`chatbox`），自动生成 `sk-ai8-<32 位 hex>` 或使用自定义 Key；可随时禁用/删除，持久化于 `SETTINGS_FILE`。
- 客户端仍然使用 `Authorization: Bearer <API Key>`；日志与用量统计会记录对应的 `key_name`。

## 请求日志与花费统计

- 环形缓冲默认保留最近 1000 条请求元数据，并默认持久化到 `REQUEST_LOG_FILE`（`/data/request_logs.json`，原子写入、权限 `0600`），重启/更新不丢失；不保存消息正文、Prompt、附件数据。
- 每条日志包含：请求/上游模型、`key_name`、状态码、短错误标签、是否流式、会话是否复用、图片/文件数量、TTFT、总耗时、prompt/completion/total tokens、花费及 `cost_source`。
- `cost_source`：`actual` 来自流式/非流式响应 Meta 中的 `useIntegral` / `integral` / `cost` / `deductIntegral`；否则 `estimated` 来自模型 `attr.integral`；都没有则为 `null`。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LISTEN_ADDR` | `0.0.0.0:8080` | 监听地址 |
| `PROXY_API_KEY` | （必填） | OpenAI 客户端默认 API Key |
| `ADMIN_KEY` | （必填） | 旧 `/admin/token`、`/admin/status` 的 `X-Admin-Key` |
| `AI8_TOKEN` | 空 | 初始上游 `auth.token`（油猴脚本/面板可热更新） |
| `SITE_URL` / `API_BASE_URL` / `APP_VERSION` / `LOCALE` | 内置默认 | 上游站点与 API 参数 |
| `TOKEN_FILE` | `/data/token.json` | 热更新上游 Token 持久化路径 |
| `WEB_USERNAME` | `admin` | 面板登录用户名 |
| `WEB_PASSWORD` | 空 | 首次启动且 `AUTH_FILE` 不存在时必填；之后以持久化哈希为准 |
| `AUTH_FILE` | `/data/auth.json` | 登录用户名/密码哈希持久化文件（`0600`） |
| `SETTINGS_FILE` | `/data/settings.json` | 动态设置与命名 API Key 持久化文件（`0600`） |
| `REQUEST_LOG_FILE` | `/data/request_logs.json` | 请求日志元数据持久化文件（`0600`）；设为空字符串则仅保存在内存、重启清空 |
| `REQUEST_LOG_MAX_ENTRIES` | `1000` | 保留的最近请求日志条数（1–10000，越界自动夹紧） |
| `WEB_SESSION_TTL_SECS` | `86400` | 网页面板登录会话有效期（秒） |
| `TRUST_PROXY` | `false` | 是否信任反代传入的 `X-Forwarded-For` / `X-Real-IP` / `X-Forwarded-Host`；直连公网时保持 `false`，否则可被伪造 |
| `ALLOW_PRIVATE_URLS` | `false` | 允许附件 URL 访问私网/本机地址（关闭 SSRF 防护，仅限可信内网） |
| `AUTO_DISCOVER_UPSTREAM` | `true` | 启动时从 `SITE_URL` 入口 JS 自动发现 API Base URL / APP_VERSION；**会覆盖** `API_BASE_URL` / `APP_VERSION`，如需固定请设为 `false` |
| `SESSION_MODE` | `reuse` | 初始会话模式：`reuse` / `ephemeral` |
| `MAX_SESSIONS` | `64` | 会话池上限（1–4096，可在面板热更新） |
| `SESSION_TTL_SECS` | `3600` | 会话空闲 TTL（0 表示永不过期，最大 30 天，可热更新） |
| `DELETE_EVICTED_SESSIONS` | `true` | 回收/过期时是否在上游删除会话 |
| `DEFAULT_WEB_SEARCH` | `false` | 请求未显式指定时默认是否开启联网搜索 |
| `MODEL_CACHE_TTL_SECS` | `300` | 模型列表缓存 TTL（1–86400，可热更新） |
| `MAX_BODY_MB` / `MAX_DOWNLOAD_MB` | `50` / `20` | 请求体与下载限制 |
| `UPSTREAM_PROXY` | 空 | 可选上游出站代理（`http://` / `https://` / `socks5://` / `socks5h://`，可带 `user:pass@`）；初始值写入 `SETTINGS_FILE`，之后可在面板热更新与测速，密码始终脱敏 |
| `UPSTREAM_TIMEOUT_SECS` / `JSON_TIMEOUT_SECS` / `DOWNLOAD_TIMEOUT_SECS` | `180` / `60` / `30` | 上游流式 / JSON 管理 / 附件下载超时 |
| `STATUS_CHECK_INTERVAL_SECS` | `1800` | 后台 Token 存活检查间隔（0 关闭） |
| `RUST_LOG` | `info` | 日志级别 |

> 注：`SESSION_MODE`、`MAX_SESSIONS`、`SESSION_TTL_SECS`、`DELETE_EVICTED_SESSIONS`、`DEFAULT_WEB_SEARCH`、`MODEL_CACHE_TTL_SECS`、`UPSTREAM_PROXY` 仅在 `SETTINGS_FILE` 不存在时作为初始值写入；之后在面板保存的值持久化生效，重启后以文件为准。环境变量的越界值会被夹紧到上述范围，并与 `PUT /admin/api/settings` 共用同一组上限常量。

## 接口与凭证说明

- `ai8.rcouyi.com` 登录页开启了滑块验证码（`captchaOffLogin: false`, `captchaMode: "slide"`），本代理**不实现也不绕过验证码**。
- 推荐方式：在账号里绑定 **Passkey**（1Password / 指纹）快速人工登录，配合仓库自带的油猴脚本 [`tampermonkey/ai8-token-sync.user.js`](tampermonkey/ai8-token-sync.user.js) 自动将最新 `localStorage.userStore.auth.token` 同步到 `POST /admin/token`，或直接在 `/admin` 面板粘贴。

## 通过 GitHub Actions 构建镜像并部署到 VPS

将仓库推送到 GitHub（`main` / `master` 分支）后，[`.github/workflows/docker.yml`](.github/workflows/docker.yml) 自动执行：

1. **test job**（所有 push 与 PR）：`cargo test --all-targets`、`cargo clippy --all-targets`。
2. **docker job**（仅 push 到 `main`/`master` 或 `v*` tag，PR 跳过；`chore(release):` 开头的自动提交跳过）：
   - 发布 job 使用仓库级并发组 `docker-release-publish`（`cancel-in-progress: false`）串行，tag push 与 main push 不会同时分配版本号；`test` job 仍按 ref 并行。
   - **tag push**：必须严格匹配 `^v[0-9]+\.[0-9]+\.[0-9]+$`，直接使用 `github.ref_name`（例如 `v0.2.0` → `0.2.0`），不 bump、不改动其他 tag。
   - **分支 push**：只统计严格 semver 的 `v*` tag（忽略 `vfoo` 等），取最高版本 patch + 1（如 `v0.1.1` → `0.1.2`）；尚无 tag 时使用 `Cargo.toml` 版本（起始 **`0.1.1`**）。
   - 构建前把版本写入 `Cargo.toml` 的 **`[package]`** 段（仅该段，遇到其他 section 停止）。
   - **顺序安全**：先只推送候选镜像 `:sha-<short>`；随后执行受保护的 Git 决策（分支运行重新 fetch 并确认 HEAD 仍等于 `origin/<branch>`，tag 运行确认远端 tag 仍指向本提交），通过后才提交 `chore(release): vX.Y.Z [skip ci]` 并创建/推送 tag。过期分支或已存在的 tag 只会告警并跳过正式别名，绝不会覆盖已有版本或 `:latest`。
   - 正式别名通过 `docker buildx imagetools create` 从候选镜像即时复制（零重建）：`:X.Y.Z`、`:vX.Y.Z`，默认分支额外 `:latest`；候选 `:sha-<short>` 始终保留。
   > 如你的 VPS 只有 `amd64`，可在 workflow 中去掉 `linux/arm64` 以大幅缩短构建时间。

部署步骤：

1. 在 VPS 上准备 `.env`（从 `.env.example` 复制并修改 `PROXY_API_KEY`、`ADMIN_KEY`、`WEB_PASSWORD`）：
   ```bash
   cp .env.example .env
   nano .env
   ```
2. 修改 `docker-compose.yml` 中的镜像地址后启动：
   ```bash
   docker compose pull
   docker compose up -d
   ```
   > 建议使用 Caddy / Nginx / Cloudflare Tunnel 反代为 HTTPS，**不要把明文 HTTP 的 `/admin` 与 `/admin/token` 暴露在公网**。

## 接入客户端 / Magpie / New API

- **Base URL**：`https://your-proxy.example.com/v1`
- **API Key**：`.env` 中的 `PROXY_API_KEY`（内置密钥 `default`），或在 `/admin` 面板「Token 与密钥」中创建的任意命名 API Key。

### 手动推送 / 验证 Token（旧接口）

```bash
# 推送 Token
curl -X POST https://your-proxy.example.com/admin/token \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: $ADMIN_KEY" \
  -d '{"token":"YOUR_AI8_AUTH_TOKEN"}'

# 查看状态与余额
curl https://your-proxy.example.com/admin/status \
  -H "X-Admin-Key: $ADMIN_KEY"
```

### 安装油猴自动同步脚本

1. 在 Chrome 的篡改猴（Tampermonkey）新建脚本，粘贴 `tampermonkey/ai8-token-sync.user.js` 并保存。
2. 打开 `https://ai8.rcouyi.com/`，点击篡改猴菜单 → **配置代理地址与 Admin Key**。
3. 以后每次打开页面或重新登录，脚本仅在 `auth.token` 变化时自动推送到你的代理。

## 多模态请求示例

```bash
curl https://your-proxy.example.com/v1/chat/completions \
  -H "Authorization: Bearer $PROXY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-id-from-/v1/models>",
    "stream": true,
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "请总结附件要点"},
          {"type": "image_url", "image_url": {"url": "https://example.com/sample.png"}},
          {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}
        ]
      }
    ]
  }'
```

## 风险与限制

- 仅限个人自用，注意控制并发与频率。
- 上游 Web 接口不原生支持 OpenAI `tools` / `function_call` 与严格 `response_format` JSON Schema。
- 请求日志元数据默认持久化到 `REQUEST_LOG_FILE`（`/data/request_logs.json`；`REQUEST_LOG_FILE=""` 时仅保存在内存、重启清空）；登录会话保存在内存中，容器重启后清空；`token.json`、`auth.json`、`settings.json`、`request_logs.json` 均持久化在 `/data` 卷。
- 本项目使用 `FROM scratch` 镜像，容器内无 `curl` / `sh`，请从外部反代或监控工具访问 `GET /healthz` 做健康检查。
