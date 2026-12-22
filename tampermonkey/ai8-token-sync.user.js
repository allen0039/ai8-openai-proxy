// ==UserScript==
// @name         AI8 Token Sync to OpenAI Proxy
// @namespace    https://ai8.rcouyi.com/
// @version      0.1.0
// @description  Sync your logged-in ai8.rcouyi.com auth.token to your self-hosted ai8-openai-proxy
// @match        https://ai8.rcouyi.com/*
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_registerMenuCommand
// @connect      *
// ==/UserScript==

(function () {
  "use strict";

  const DEFAULT_PROXY_URL = "https://your-proxy.example.com/admin/token";
  const DEFAULT_ADMIN_KEY = "";

  function getConfig() {
    return {
      proxyUrl: GM_getValue("proxyUrl", DEFAULT_PROXY_URL).trim(),
      adminKey: GM_getValue("adminKey", DEFAULT_ADMIN_KEY).trim(),
      lastToken: GM_getValue("lastToken", ""),
    };
  }

  function readToken() {
    try {
      const raw = localStorage.getItem("userStore");
      if (!raw) return "";
      const parsed = JSON.parse(raw);
      return (parsed && parsed.auth && parsed.auth.token ? String(parsed.auth.token) : "").trim();
    } catch {
      return "";
    }
  }

  function syncToken(force = false) {
    const cfg = getConfig();
    if (!cfg.proxyUrl || !cfg.adminKey || cfg.proxyUrl.includes("your-proxy.example.com")) {
      return;
    }

    const token = readToken();
    if (!token) return;
    if (!force && token === cfg.lastToken) return;

    GM_xmlhttpRequest({
      method: "POST",
      url: cfg.proxyUrl,
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Key": cfg.adminKey,
      },
      data: JSON.stringify({ token }),
      timeout: 15000,
      onload(resp) {
        if (resp.status >= 200 && resp.status < 300) {
          GM_setValue("lastToken", token);
          console.log("[ai8-token-sync] Token synced:", resp.responseText);
        } else {
          console.warn("[ai8-token-sync] Sync failed:", resp.status, resp.responseText);
        }
      },
      onerror(err) {
        console.warn("[ai8-token-sync] Network error:", err);
      },
    });
  }

  GM_registerMenuCommand("配置代理地址与 Admin Key", () => {
    const cfg = getConfig();
    const proxyUrl = window.prompt("输入代理更新地址（例如 https://ai8.example.com/admin/token）", cfg.proxyUrl);
    if (proxyUrl === null) return;
    const adminKey = window.prompt("输入 ADMIN_KEY", cfg.adminKey);
    if (adminKey === null) return;
    GM_setValue("proxyUrl", proxyUrl.trim());
    GM_setValue("adminKey", adminKey.trim());
    syncToken(true);
    window.alert("已保存并尝试同步当前 Token（可在控制台查看结果）。");
  });

  GM_registerMenuCommand("立即同步当前 Token", () => {
    syncToken(true);
    window.alert("已触发同步（可在控制台查看结果）。");
  });

  // Check once on load and periodically in case the user re-logs in via Passkey.
  syncToken(false);
  window.addEventListener("storage", (e) => {
    if (e.key === "userStore") syncToken(false);
  });
  setInterval(() => syncToken(false), 30000);
})();
