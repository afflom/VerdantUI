#!/usr/bin/env node
import{createRequire as __vcr}from'node:module';const require=__vcr(import.meta.url);
var __defProp = Object.defineProperty;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __esm = (fn, res, err) => function __init() {
  if (err) throw err[0];
  try {
    return fn && (res = (0, fn[__getOwnPropNames(fn)[0]])(fn = 0)), res;
  } catch (e) {
    throw err = [e], e;
  }
};
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};

// src/engine/prismIpnsRead.ts
var MAX_RECORD_BYTES;
var init_prismIpnsRead = __esm({
  "src/engine/prismIpnsRead.ts"() {
    MAX_RECORD_BYTES = 10 * 1024;
  }
});

// model/verdant-bootstrap.json
var verdant_bootstrap_default;
var init_verdant_bootstrap = __esm({
  "model/verdant-bootstrap.json"() {
    verdant_bootstrap_default = {
      schema: "verdant-ui/bootstrap-manifest/1",
      purpose: "Authoritative Verdant ecosystem bootstrap participation manifest \u2014 names the Verdant kernel, Verdant Studio, VerdantUI, and Verdant-hosted dependency capsules by canonical stitch://verdant/ URIs so browsers, phones, and local hosts verify, hold, and exchange shards together.",
      packages: [
        {
          name: "stitch://verdant/engine",
          role: "verdant-kernel",
          repository: "afflom/verdant-engine",
          version: "2.22.4",
          capsuleKappa: "fe3f010acf39f7d6918c7729bcc4a0daf2c33b28dc831af4756670f9e5c9913c",
          capsuleByteLen: 917172,
          dataShardsK: 4,
          totalShardsN: 8,
          pinRelays: [
            "https://cdn.jsdelivr.net/gh/afflom/verdant-engine@stitch-mirror/v2.22.4/frame-pin.json",
            "https://raw.githubusercontent.com/afflom/verdant-engine/stitch-mirror/v2.22.4/frame-pin.json"
          ],
          shardRelays: [
            "https://cdn.jsdelivr.net/gh/afflom/verdant-engine@stitch-mirror/v2.22.4/shards",
            "https://raw.githubusercontent.com/afflom/verdant-engine/stitch-mirror/v2.22.4/shards",
            "https://afflom.github.io/verdant-engine/stitch/v2.22.4/shards"
          ],
          serviceParts: ["studio", "catalogs", "demo", "docs"],
          mirrors: [
            "https://github.com/afflom/verdant-engine",
            "https://afflom.github.io/verdant-engine/"
          ]
        },
        {
          name: "stitch://verdant/studio",
          role: "verdant-studio",
          repository: "afflom/verdant-studio",
          commit: "77a336569643eb51316d31cdfa6d34bc176b53bd",
          mirrors: [
            "https://github.com/afflom/verdant-studio"
          ]
        },
        {
          name: "stitch://verdant/verdant-ui",
          role: "verdant-ui-kernel",
          repository: "afflom/VerdantUI",
          pinUrl: "./verdant-pin.json",
          servicePinsUrl: "./generated/service-pins.json",
          shardBaseUrl: "./shards",
          serviceParts: ["holo", "models", "toolchain"],
          mirrors: [
            "https://github.com/afflom/VerdantUI",
            "https://afflom.github.io/VerdantUI/"
          ]
        }
      ],
      dependencies: [
        {
          name: "stitch://verdant/deps/uor-matmul",
          sourceRepository: "UOR-Foundation/uor-matmul",
          capsuleKappa: "fed21010ac9f3f0e116f55eefc0df9cf0b04d7c9eb2f59abfa0b5ddc09706495",
          commit: "c00aa3bb34bdc7e8b0348879b5c32b4e842b1c4a",
          crates: ["uor-matmul", "uor-matmul-codec", "uor-matmul-core", "uor-matmul-gemm", "uor-matmul-kernels"]
        },
        {
          name: "stitch://verdant/deps/uor-compression",
          sourceRepository: "UOR-Foundation/compression",
          capsuleKappa: "fd7fec1fef86bd6fec928321eed8b3baee5d6460925c3e9eb02f2fccc6fb89f6",
          commit: "88bfaf1d7ff1709b65c923966a009c9078720665",
          crates: ["uorc", "uorc_compress", "uorc_decompress", "uorc_search"]
        },
        {
          name: "stitch://verdant/deps/prismpm",
          sourceRepository: "UOR-Foundation/prismpm",
          capsuleKappa: "f97457b0afe8cb56d2de64186e214d8f904a36eb56bad81ab9e17717d3c5800e",
          commit: "67ba3a17656fae808cfa9e6b7419591e35c977c6",
          artifacts: ["lean-kernel.mjs", "lean-kernel.wasm.gz", "base.ndjson.gz"]
        },
        {
          name: "stitch://verdant/deps/lexlean",
          sourceRepository: "UOR-Foundation/lexlean",
          capsuleKappa: "c684c1e36314d5fc2a67674db46707c130e50fd65d0eeba2f8cb8dffdc061155",
          commit: "9ba600d071b2bfa6ca990fd38d92a4c47fa9d39c",
          artifacts: ["lexlean-9ba600d.wasm.gz"]
        },
        {
          name: "stitch://verdant/vtensor",
          sourceRepository: "afflom/vTensor",
          role: "ggml-wasm-simd-provider"
        }
      ],
      transportRoutes: [
        {
          id: "delegated-ipfs",
          label: "Public Directory (delegated-ipfs.dev)",
          url: "https://delegated-ipfs.dev",
          kind: "delegated-routing",
          operations: ["ipns:read", "ipns:write", "providers:read"],
          failureDomain: "shipyard-delegated-routing",
          throttleScope: "scope:delegated-ipfs.dev",
          operator: "IPFS Shipyard",
          evidencedWrite: true,
          authorized: true,
          policyAllowed: true
        },
        {
          id: "dweb-link",
          label: "Public Gateway (dweb.link)",
          url: "https://dweb.link",
          kind: "trustless-gateway",
          operations: ["ipns:read", "car:read", "block:read"],
          failureDomain: "protocol-labs-kubo-gateway",
          throttleScope: "scope:dweb.link",
          operator: "Protocol Labs",
          evidencedWrite: false,
          authorized: true,
          policyAllowed: true
        },
        {
          id: "trustless-gateway",
          label: "Public Gateway (trustless-gateway.link)",
          url: "https://trustless-gateway.link",
          kind: "trustless-gateway",
          operations: ["ipns:read", "car:read", "block:read"],
          failureDomain: "web3-storage-trustless",
          throttleScope: "scope:trustless-gateway.link",
          operator: "Web3.Storage",
          evidencedWrite: false,
          authorized: true,
          policyAllowed: true
        },
        {
          id: "inbrowser-link",
          label: "Public Gateway (inbrowser.link)",
          url: "https://inbrowser.link",
          kind: "trustless-gateway",
          operations: ["ipns:read", "car:read"],
          failureDomain: "helia-service-worker",
          throttleScope: "scope:inbrowser.link",
          operator: "IPFS Helia",
          evidencedWrite: false,
          authorized: true,
          policyAllowed: true
        }
      ],
      ipfsGatewayVerificationPolicy: {
        minVerifiedRoutes: 2
      }
    };
  }
});

// src/engine/verdantLiveUpdater.ts
var init_verdantLiveUpdater = __esm({
  "src/engine/verdantLiveUpdater.ts"() {
  }
});

// src/engine/verdantOpenTransport.ts
function encodeVarint(n) {
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`refused: invalid unsigned varint ${n}`);
  }
  const out = [];
  let v = n;
  while (v >= 128) {
    out.push(v & 127 | 128);
    v = Math.floor(v / 128);
  }
  out.push(v);
  return new Uint8Array(out);
}
function decodeVarint(bytes, offset) {
  let value = 0;
  let shift = 1;
  let pos = offset;
  while (pos < bytes.byteLength) {
    const b = bytes[pos++];
    value += (b & 127) * shift;
    if ((b & 128) === 0) {
      return { value, nextOffset: pos };
    }
    shift *= 128;
    if (shift > Number.MAX_SAFE_INTEGER) {
      throw new Error("refused: varint overflow");
    }
  }
  throw new Error("refused: truncated varint");
}
function base32EncodeLower(bytes) {
  let out = "";
  let bits = 0;
  let buffer = 0;
  for (let i = 0; i < bytes.byteLength; i++) {
    buffer = buffer << 8 | bytes[i];
    bits += 8;
    while (bits >= 5) {
      bits -= 5;
      out += BASE32_ALPHABET[buffer >>> bits & 31];
    }
  }
  if (bits > 0) {
    out += BASE32_ALPHABET[buffer << 5 - bits & 31];
  }
  return out;
}
function base32DecodeLower(str2) {
  const out = [];
  let bits = 0;
  let buffer = 0;
  for (let i = 0; i < str2.length; i++) {
    const val = BASE32_LOOKUP.get(str2[i]);
    if (val === void 0) {
      throw new Error(`refused: invalid base32 character "${str2[i]}"`);
    }
    buffer = buffer << 5 | val;
    bits += 5;
    if (bits >= 8) {
      bits -= 8;
      out.push(buffer >>> bits & 255);
    }
  }
  return new Uint8Array(out);
}
function concatBytes(parts) {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}
function cooldownKeyForUrl(rawUrl) {
  const trimmed = rawUrl.trim();
  try {
    return new URL(trimmed).origin.toLowerCase();
  } catch {
    return trimmed.replace(/\/+$/, "").toLowerCase();
  }
}
function hostOnlyForUrl(rawUrl) {
  const trimmed = rawUrl.trim();
  try {
    return new URL(trimmed).host.toLowerCase();
  } catch {
    return trimmed.replace(/^https?:\/\//i, "").split("/")[0]?.toLowerCase() || trimmed;
  }
}
function scopeKeyForRoute(rawUrl, throttleScope) {
  const trimmed = throttleScope?.trim();
  if (trimmed) return `scope:${trimmed.toLowerCase()}`;
  const originKey = cooldownKeyForUrl(rawUrl);
  return originKey ? `scope:${originKey}` : null;
}
function computeModeledBackoffWithJitterMs(failureCount, opts) {
  const baseMs = Math.max(0, opts?.baseMs ?? DEFAULT_OPAQUE_NETWORK_COOLDOWN_MS);
  const maxMs = Math.max(baseMs, opts?.maxMs ?? MAX_OPAQUE_NETWORK_COOLDOWN_MS);
  const count = Math.max(1, Math.floor(failureCount));
  const rawExp = Math.min(maxMs, baseMs * Math.pow(2, count - 1));
  const ratio = Math.max(0, opts?.jitterRatio ?? 0.15);
  const rand = opts?.randomFn ? opts.randomFn() : Math.random();
  const jitter = Math.round(rawExp * ratio * Math.min(1, Math.max(0, rand)));
  return Math.min(MAX_GATEWAY_COOLDOWN_MS, rawExp + jitter);
}
function parseGatewayRetryAfterMs(headerOrSec, nowMs = Date.now()) {
  if (typeof headerOrSec === "number") {
    return Number.isFinite(headerOrSec) && headerOrSec >= 0 ? Math.min(Math.round(headerOrSec * 1e3), MAX_GATEWAY_COOLDOWN_MS) : null;
  }
  if (typeof headerOrSec !== "string") return null;
  const trimmed = headerOrSec.trim();
  if (!trimmed) return null;
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    const seconds = Number(trimmed);
    return Number.isFinite(seconds) && seconds >= 0 ? Math.min(Math.round(seconds * 1e3), MAX_GATEWAY_COOLDOWN_MS) : null;
  }
  const dateMs = Date.parse(trimmed);
  if (!Number.isNaN(dateMs)) {
    return Math.min(Math.max(0, dateMs - nowMs), MAX_GATEWAY_COOLDOWN_MS);
  }
  return null;
}
function markGatewayRateLimited(url, retryAfterHeaderOrSec, nowMs = Date.now(), opts) {
  const key = cooldownKeyForUrl(url);
  if (!key) return 0;
  const parsedMs = parseGatewayRetryAfterMs(retryAfterHeaderOrSec, nowMs);
  const cooldownMs = parsedMs !== null ? parsedMs : DEFAULT_GATEWAY_429_COOLDOWN_MS;
  const until = nowMs + cooldownMs;
  const prev = gatewayCooldownUntilMs.get(key) ?? 0;
  if (until > prev) {
    gatewayCooldownUntilMs.set(key, until);
  }
  const sKey = scopeKeyForRoute(url, opts?.throttleScope);
  if (sKey) {
    const prevScope = gatewayCooldownUntilMs.get(sKey) ?? 0;
    if (until > prevScope) {
      gatewayCooldownUntilMs.set(sKey, until);
    }
  }
  return cooldownMs;
}
function markRouteRateLimited(url, retryAfterHeaderOrSec, nowMs = Date.now(), opts) {
  const originKey = cooldownKeyForUrl(url);
  const sKey = scopeKeyForRoute(url, opts?.throttleScope);
  if (!originKey && !sKey) return 0;
  const countKey = sKey ?? originKey;
  const failures = (routeFailureCount.get(countKey) ?? 0) + 1;
  routeFailureCount.set(countKey, failures);
  const parsedMs = parseGatewayRetryAfterMs(retryAfterHeaderOrSec, nowMs);
  const modeledMs = computeModeledBackoffWithJitterMs(failures, { randomFn: opts?.randomFn });
  const cooldownMs = Math.min(
    MAX_GATEWAY_COOLDOWN_MS,
    Math.max(parsedMs !== null ? parsedMs : DEFAULT_GATEWAY_429_COOLDOWN_MS, modeledMs)
  );
  const until = nowMs + cooldownMs;
  for (const k of [originKey, sKey]) {
    if (!k) continue;
    const prev = gatewayCooldownUntilMs.get(k) ?? 0;
    if (until > prev) gatewayCooldownUntilMs.set(k, until);
  }
  return cooldownMs;
}
function markRouteOpaqueNetworkError(url, opts) {
  const nowMs = opts?.nowMs ?? Date.now();
  const originKey = cooldownKeyForUrl(url);
  const sKey = scopeKeyForRoute(url, opts?.throttleScope);
  if (!originKey && !sKey) return 0;
  const countKey = sKey ?? originKey;
  const failures = (routeFailureCount.get(countKey) ?? 0) + 1;
  routeFailureCount.set(countKey, failures);
  const cooldownMs = computeModeledBackoffWithJitterMs(failures, { randomFn: opts?.randomFn });
  const until = nowMs + cooldownMs;
  for (const k of [originKey, sKey]) {
    if (!k) continue;
    const prev = gatewayCooldownUntilMs.get(k) ?? 0;
    if (until > prev) gatewayCooldownUntilMs.set(k, until);
  }
  return cooldownMs;
}
function markScopePolicyDenied(url, reason, opts) {
  const nowMs = opts?.nowMs ?? Date.now();
  const originKey = cooldownKeyForUrl(url);
  const sKey = scopeKeyForRoute(url, opts?.throttleScope);
  for (const k of [originKey, sKey]) {
    if (k) scopePolicyDenials.set(k, { reason, recordedAtMs: nowMs });
  }
}
function getScopePolicyDenialReason(url, throttleScope) {
  const sKey = scopeKeyForRoute(url, throttleScope);
  if (sKey && scopePolicyDenials.has(sKey)) {
    return scopePolicyDenials.get(sKey).reason;
  }
  const originKey = cooldownKeyForUrl(url);
  if (originKey && scopePolicyDenials.has(originKey)) {
    return scopePolicyDenials.get(originKey).reason;
  }
  return null;
}
function getRouteCooldownRemainingMs(url, throttleScope, nowMs = Date.now()) {
  let maxRemaining = 0;
  const originKey = cooldownKeyForUrl(url);
  const sKey = scopeKeyForRoute(url, throttleScope);
  for (const key of [originKey, sKey]) {
    if (!key) continue;
    const until = gatewayCooldownUntilMs.get(key);
    if (until === void 0) continue;
    const remaining = until - nowMs;
    if (remaining <= 0) {
      gatewayCooldownUntilMs.delete(key);
      continue;
    }
    if (remaining > maxRemaining) maxRemaining = remaining;
  }
  return maxRemaining;
}
function getGatewayCooldownRemainingMs(url, nowMs = Date.now()) {
  const key = cooldownKeyForUrl(url);
  if (!key) return 0;
  const until = gatewayCooldownUntilMs.get(key);
  if (until === void 0) return 0;
  const remaining = until - nowMs;
  if (remaining <= 0) {
    gatewayCooldownUntilMs.delete(key);
    return 0;
  }
  return remaining;
}
function isGatewayRateLimited(url, nowMs = Date.now()) {
  return getGatewayCooldownRemainingMs(url, nowMs) > 0;
}
function clearGatewayCooldown(url, throttleScope) {
  const key = cooldownKeyForUrl(url);
  if (key) {
    gatewayCooldownUntilMs.delete(key);
    routeFailureCount.delete(key);
    scopePolicyDenials.delete(key);
  }
  const sKey = scopeKeyForRoute(url, throttleScope);
  if (sKey) {
    gatewayCooldownUntilMs.delete(sKey);
    routeFailureCount.delete(sKey);
    scopePolicyDenials.delete(sKey);
  }
}
function parseRetryAfterSeconds(headerVal) {
  const ms = parseGatewayRetryAfterMs(headerVal);
  return ms !== null ? ms / 1e3 : null;
}
function formatDelegatedGatewayRecoveryHint(baseUrl, detail) {
  return `refused: Delegated Routing V1 PUT ${detail} on ${hostOnlyForUrl(baseUrl)}. Configure a custom Delegated Routing URL (ipnsRoutingUrl) or Open Mailbox URL (openMailboxUrl) in Settings, or switch egress IP.`;
}
async function publishIpnsRecordDelegated(routingBaseUrl, ipnsName, signedRecordBytes, fetchImpl = globalThis.fetch.bind(globalThis), opts) {
  const base = routingBaseUrl.replace(/\/+$/, "");
  const host = hostOnlyForUrl(base);
  const stage = opts?.stage ?? "head-put";
  const nowMs = opts?.nowMs ?? Date.now();
  const denialReason = getScopePolicyDenialReason(base, opts?.throttleScope);
  if (denialReason) {
    throw new TransportFailureError(
      formatDelegatedGatewayRecoveryHint(base, `scope policy denied (${denialReason})`),
      {
        stage,
        operation: "ipns:write",
        host,
        status: 403,
        exposedRetryAfterSec: null,
        opaqueNetworkError: false,
        scopeDenied: true,
        indeterminateOutcome: false
      }
    );
  }
  const activeCooldownMs = getRouteCooldownRemainingMs(base, opts?.throttleScope, nowMs);
  if (activeCooldownMs > 0) {
    throw new TransportFailureError(
      formatDelegatedGatewayRecoveryHint(
        base,
        `rate-limited with HTTP 429 cooldown active (Retry-After: ${Math.ceil(activeCooldownMs / 1e3)}s)`
      ),
      {
        stage,
        operation: "ipns:write",
        host,
        status: 429,
        exposedRetryAfterSec: Math.ceil(activeCooldownMs / 1e3),
        opaqueNetworkError: false,
        scopeDenied: false,
        indeterminateOutcome: false
      }
    );
  }
  const url = `${base}/routing/v1/ipns/${encodeURIComponent(ipnsName)}`;
  const bodyBuf = signedRecordBytes.buffer.slice(
    signedRecordBytes.byteOffset,
    signedRecordBytes.byteOffset + signedRecordBytes.byteLength
  );
  const maxAttempts = Math.max(1, opts?.maxAttempts ?? DELEGATED_PUT_DEFAULT_MAX_ATTEMPTS);
  const netMaxAttempts = opts?.maxAttempts !== void 0 ? Math.min(maxAttempts, 3) : Math.min(maxAttempts, DELEGATED_PUT_TYPE_ERROR_DEFAULT_MAX_ATTEMPTS);
  const baseDelayMs = Math.max(0, opts?.baseDelayMs ?? DELEGATED_PUT_DEFAULT_BASE_DELAY_MS);
  const sleepImpl = opts?.sleepImpl ?? ((ms) => new Promise((resolve5) => setTimeout(resolve5, ms)));
  let lastError = null;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    let res;
    try {
      res = await fetchImpl(url, {
        method: "PUT",
        headers: { "Content-Type": "application/vnd.ipfs.ipns-record" },
        body: bodyBuf
      });
    } catch (err) {
      if (err instanceof TypeError) {
        const netMsg = err.message || "Failed to fetch";
        const netErr = new TransportFailureError(
          formatDelegatedGatewayRecoveryHint(
            base,
            `network/CORS failure (${netMsg} \u2014 possible browser CORS block on HTTP 429 rate-limit or unreachable gateway)`
          ),
          {
            stage: stage === "head-put" ? "preflight-or-network" : stage,
            operation: "ipns:write",
            host,
            status: null,
            browserError: netMsg,
            exposedRetryAfterSec: null,
            opaqueNetworkError: true,
            scopeDenied: false,
            indeterminateOutcome: false
          }
        );
        if (attempt + 1 < netMaxAttempts) {
          lastError = netErr;
          const shortDelay = Math.min(baseDelayMs, 250);
          const jitter = shortDelay > 0 ? Math.floor(Math.random() * Math.min(75, shortDelay)) : 0;
          await sleepImpl(shortDelay + jitter);
          continue;
        }
        markRouteOpaqueNetworkError(base, {
          throttleScope: opts?.throttleScope,
          nowMs: opts?.nowMs,
          randomFn: opts?.randomFn
        });
        throw netErr;
      }
      const errName = err instanceof Error ? err.name : "";
      const errMsg = err instanceof Error ? err.message : String(err);
      if (errName === "AbortError" || /timeout|timed out|abort/i.test(errMsg)) {
        throw new TransportFailureError(
          formatDelegatedGatewayRecoveryHint(base, `timed out (${errMsg || "timeout"})`),
          {
            stage,
            operation: "ipns:write",
            host,
            status: null,
            browserError: errMsg || "timeout",
            exposedRetryAfterSec: null,
            opaqueNetworkError: false,
            scopeDenied: false,
            indeterminateOutcome: true
          }
        );
      }
      throw err;
    }
    if (res.ok) {
      clearGatewayCooldown(base, opts?.throttleScope);
      return;
    }
    if (res.status === 403 || res.status === 451) {
      const reason = `HTTP ${res.status} policy denial`;
      markScopePolicyDenied(base, reason, { throttleScope: opts?.throttleScope, nowMs: opts?.nowMs });
      throw new TransportFailureError(formatDelegatedGatewayRecoveryHint(base, reason), {
        stage,
        operation: "ipns:write",
        host,
        status: res.status,
        exposedRetryAfterSec: null,
        opaqueNetworkError: false,
        scopeDenied: true,
        indeterminateOutcome: false
      });
    }
    const retryAfterHeader = res.headers?.get?.("Retry-After") ?? null;
    const retryAfterSec = parseRetryAfterSeconds(retryAfterHeader);
    if (res.status === 429 && retryAfterSec !== null && retryAfterSec > DELEGATED_PUT_MAX_RETRY_AFTER_SECONDS) {
      markRouteRateLimited(base, retryAfterHeader, opts?.nowMs, {
        throttleScope: opts?.throttleScope,
        randomFn: opts?.randomFn
      });
      throw new TransportFailureError(
        formatDelegatedGatewayRecoveryHint(
          base,
          `rate-limited with HTTP 429 (Retry-After: ${Math.ceil(retryAfterSec)}s; Cloudflare/gateway cooldown active)`
        ),
        {
          stage,
          operation: "ipns:write",
          host,
          status: 429,
          exposedRetryAfterSec: Math.ceil(retryAfterSec),
          opaqueNetworkError: false,
          scopeDenied: false,
          indeterminateOutcome: false
        }
      );
    }
    const statusErr = res.status === 429 ? new TransportFailureError(formatDelegatedGatewayRecoveryHint(base, "rate-limited with HTTP 429"), {
      stage,
      operation: "ipns:write",
      host,
      status: 429,
      exposedRetryAfterSec: retryAfterSec !== null ? Math.ceil(retryAfterSec) : null,
      opaqueNetworkError: false,
      scopeDenied: false,
      indeterminateOutcome: false
    }) : new TransportFailureError(`refused: Delegated Routing V1 PUT failed with HTTP ${res.status}`, {
      stage,
      operation: "ipns:write",
      host,
      status: res.status,
      exposedRetryAfterSec: retryAfterSec !== null ? Math.ceil(retryAfterSec) : null,
      opaqueNetworkError: false,
      scopeDenied: false,
      indeterminateOutcome: res.status === 504 || res.status === 408
    });
    if (DELEGATED_PUT_RETRYABLE_STATUSES.has(res.status) && attempt + 1 < maxAttempts) {
      lastError = statusErr;
      const retryAfterMs = retryAfterSec !== null ? Math.round(retryAfterSec * 1e3) : null;
      const jitter = baseDelayMs > 0 ? Math.floor(Math.random() * Math.min(100, baseDelayMs)) : 0;
      const delayMs = retryAfterMs ?? baseDelayMs * 2 ** attempt + jitter;
      await sleepImpl(delayMs);
      continue;
    }
    if (res.status === 429) {
      markRouteRateLimited(base, retryAfterHeader, opts?.nowMs, {
        throttleScope: opts?.throttleScope,
        randomFn: opts?.randomFn
      });
    }
    throw statusErr;
  }
  throw lastError ?? new Error("refused: Delegated Routing V1 PUT failed");
}
function pbVarintField(fieldNumber, value) {
  const tag2 = encodeVarint(fieldNumber << 3 | 0);
  const v = typeof value === "bigint" ? encodeBigVarint(value) : encodeVarint(value);
  return concatBytes([tag2, v]);
}
function pbBytesField(fieldNumber, payload) {
  return concatBytes([encodeVarint(fieldNumber << 3 | 2), encodeVarint(payload.byteLength), payload]);
}
function encodeBigVarint(value) {
  if (value < 0n) throw new Error("refused: negative bigint varint");
  const out = [];
  let v = value;
  while (v >= 0x80n) {
    out.push(Number(v & 0x7fn | 0x80n));
    v >>= 7n;
  }
  out.push(Number(v));
  return new Uint8Array(out);
}
function encodeCborBigUint(major, value) {
  const v = typeof value === "bigint" ? value : BigInt(value);
  if (v < 24n) return new Uint8Array([major << 5 | Number(v)]);
  if (v < 256n) return new Uint8Array([major << 5 | 24, Number(v)]);
  if (v < 65536n) {
    const b2 = new Uint8Array(3);
    b2[0] = major << 5 | 25;
    new DataView(b2.buffer).setUint16(1, Number(v), false);
    return b2;
  }
  if (v < 0x100000000n) {
    const b2 = new Uint8Array(5);
    b2[0] = major << 5 | 26;
    new DataView(b2.buffer).setUint32(1, Number(v), false);
    return b2;
  }
  const b = new Uint8Array(9);
  b[0] = major << 5 | 27;
  new DataView(b.buffer).setBigUint64(1, v, false);
  return b;
}
function encodeCborText(s) {
  const b = textEncoder.encode(s);
  return concatBytes([encodeCborBigUint(3, b.byteLength), b]);
}
function encodeCborBytes(b) {
  return concatBytes([encodeCborBigUint(2, b.byteLength), b]);
}
function encodeIdentityCidV1(bytes) {
  if (bytes.byteLength > 8192) {
    throw new Error(`refused: identity CID payload ${bytes.byteLength} exceeds 8192-byte limit`);
  }
  const cidBytes = concatBytes([
    new Uint8Array([1, MULTICODEC_RAW, MULTIHASH_IDENTITY]),
    encodeVarint(bytes.byteLength),
    bytes
  ]);
  return `b${base32EncodeLower(cidBytes)}`;
}
function decodeIdentityCidV1(cid) {
  const clean = cid.trim();
  if (!clean.startsWith("b")) throw new Error("refused: identity CID must be base32lower");
  const raw = base32DecodeLower(clean.slice(1));
  if (raw.byteLength < 4 || raw[0] !== 1 || raw[1] !== MULTICODEC_RAW || raw[2] !== MULTIHASH_IDENTITY) {
    throw new Error("refused: not a CIDv1 raw+identity CID");
  }
  const len = decodeVarint(raw, 3);
  const start = len.nextOffset;
  if (start + len.value !== raw.byteLength) {
    throw new Error("refused: identity CID length mismatch");
  }
  return raw.slice(start);
}
function base36DecodeLower(str2) {
  const clean = str2.toLowerCase();
  let val = 0n;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean.charCodeAt(i);
    let digit = -1;
    if (ch >= 48 && ch <= 57) digit = ch - 48;
    else if (ch >= 97 && ch <= 122) digit = ch - 87;
    if (digit < 0 || digit >= 36) throw new Error("refused: invalid base36 character");
    val = val * 36n + BigInt(digit);
  }
  const hex3 = val === 0n ? "00" : val.toString(16);
  const padded = hex3.length % 2 === 1 ? `0${hex3}` : hex3;
  const out = new Uint8Array(padded.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = Number.parseInt(padded.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
function base36EncodeLower(bytes) {
  let val = 0n;
  for (let i = 0; i < bytes.length; i++) {
    val = val << 8n | BigInt(bytes[i]);
  }
  return val.toString(36);
}
function deriveEd25519IpnsName(rawPublicKey32, encoding = "base36") {
  if (rawPublicKey32.byteLength !== 32) {
    throw new Error("refused: Ed25519 raw public key must be 32 bytes");
  }
  const pbPub = concatBytes([pbVarintField(1, 1), pbBytesField(2, rawPublicKey32)]);
  const cidBytes = concatBytes([
    new Uint8Array([1, MULTICODEC_LIBP2P_KEY, MULTIHASH_IDENTITY]),
    encodeVarint(pbPub.byteLength),
    pbPub
  ]);
  return encoding === "base36" ? `k${base36EncodeLower(cidBytes)}` : `b${base32EncodeLower(cidBytes)}`;
}
function extractEd25519PubKeyFromIpnsName(ipnsName) {
  const clean = ipnsName.trim();
  let raw;
  if (clean.startsWith("k")) {
    raw = base36DecodeLower(clean.slice(1));
  } else if (clean.startsWith("b")) {
    raw = base32DecodeLower(clean.slice(1));
  } else {
    throw new Error("refused: IPNS CIDv1 name must start with k (base36) or b (base32lower)");
  }
  if (raw.byteLength < 40 || raw[0] !== 1 || raw[1] !== MULTICODEC_LIBP2P_KEY || raw[2] !== MULTIHASH_IDENTITY) {
    throw new Error("refused: IPNS name is not an Ed25519 identity libp2p-key CIDv1");
  }
  const len = decodeVarint(raw, 3);
  const pb = raw.subarray(len.nextOffset, len.nextOffset + len.value);
  if (pb.byteLength !== 36 || pb[0] !== 8 || pb[1] !== 1 || pb[2] !== 18 || pb[3] !== 32) {
    throw new Error("refused: unexpected libp2p Ed25519 PublicKey protobuf layout");
  }
  return pb.slice(4, 36);
}
async function createEd25519IpnsKeypair() {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) throw new Error("refused: WebCrypto SubtleCrypto unavailable");
  const kp = await subtle2.generateKey("Ed25519", true, ["sign", "verify"]);
  const rawPub = new Uint8Array(await subtle2.exportKey("raw", kp.publicKey));
  const publicKeyJwk = await subtle2.exportKey("jwk", kp.publicKey);
  const privateKeyJwk = await subtle2.exportKey("jwk", kp.privateKey);
  return {
    schema: "verdant/ipns-ed25519-key/1",
    ipnsName: deriveEd25519IpnsName(rawPub),
    publicKeyJwk,
    privateKeyJwk
  };
}
async function createSignedIpnsV2Record(opts) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) throw new Error("refused: WebCrypto SubtleCrypto unavailable");
  const key = await subtle2.importKey("jwk", opts.privateKeyJwk, "Ed25519", false, ["sign"]);
  const now = opts.nowMs ?? Date.now();
  const validityIso = new Date(now + (opts.validityMs ?? 24 * 36e5)).toISOString().replace("Z", "000000Z");
  const valueBuf = textEncoder.encode(opts.value);
  const validityBuf = textEncoder.encode(validityIso);
  const seq = BigInt(opts.sequence);
  const ttlNs = BigInt(Math.max(1e3, opts.ttlMs ?? 3e5)) * 1000000n;
  const cborData = concatBytes([
    encodeCborBigUint(5, 5),
    encodeCborText("TTL"),
    encodeCborBigUint(0, ttlNs),
    encodeCborText("Value"),
    encodeCborBytes(valueBuf),
    encodeCborText("Sequence"),
    encodeCborBigUint(0, seq),
    encodeCborText("Validity"),
    encodeCborBytes(validityBuf),
    encodeCborText("ValidityType"),
    encodeCborBigUint(0, 0)
  ]);
  const sigInput = concatBytes([textEncoder.encode("ipns-signature:"), cborData]);
  const sigBuf = new Uint8Array(
    await subtle2.sign(
      "Ed25519",
      key,
      sigInput.buffer.slice(sigInput.byteOffset, sigInput.byteOffset + sigInput.byteLength)
    )
  );
  if (opts.v2Only) {
    return concatBytes([pbBytesField(8, sigBuf), pbBytesField(9, cborData)]);
  }
  return concatBytes([
    pbBytesField(1, valueBuf),
    pbVarintField(3, 0),
    pbBytesField(4, validityBuf),
    pbVarintField(5, seq),
    pbVarintField(6, ttlNs),
    pbBytesField(8, sigBuf),
    pbBytesField(9, cborData)
  ]);
}
function decodeCborMap(bytes) {
  let pos = 0;
  const readLen = (additional) => {
    if (additional < 24) return additional;
    if (additional === 24) return bytes[pos++];
    if (additional === 25) {
      const v = new DataView(bytes.buffer, bytes.byteOffset + pos, 2).getUint16(0, false);
      pos += 2;
      return v;
    }
    if (additional === 26) {
      const v = new DataView(bytes.buffer, bytes.byteOffset + pos, 4).getUint32(0, false);
      pos += 4;
      return v;
    }
    if (additional === 27) {
      const v = new DataView(bytes.buffer, bytes.byteOffset + pos, 8).getBigUint64(0, false);
      pos += 8;
      return Number(v);
    }
    throw new Error(`refused: unsupported CBOR length info ${additional}`);
  };
  const readVal = () => {
    const hdr = bytes[pos++];
    const major = hdr >>> 5;
    const info = hdr & 31;
    if (major === 0) return readLen(info);
    if (major === 1) return -1 - readLen(info);
    if (major === 2) {
      const len = readLen(info);
      const slice = bytes.slice(pos, pos + len);
      pos += len;
      return slice;
    }
    if (major === 3) {
      const len = readLen(info);
      const text = new TextDecoder().decode(bytes.subarray(pos, pos + len));
      pos += len;
      return text;
    }
    if (major === 4) {
      const len = readLen(info);
      const arr = [];
      for (let i = 0; i < len; i++) arr.push(readVal());
      return arr;
    }
    if (major === 5) {
      const len = readLen(info);
      const obj = {};
      for (let i = 0; i < len; i++) {
        const k = String(readVal());
        obj[k] = readVal();
      }
      return obj;
    }
    throw new Error(`refused: unsupported CBOR major type ${major}`);
  };
  const parsed = readVal();
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("refused: IPNS V2 CBOR data must be a map");
  }
  return parsed;
}
async function verifyAndDecodeIpnsV2Record(ipnsName, recordBytes, options) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) return { ok: false, reason: "WebCrypto unavailable", ipnsName };
  let rawPub;
  try {
    rawPub = extractEd25519PubKeyFromIpnsName(ipnsName);
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "invalid IPNS name", ipnsName };
  }
  let pos = 0;
  let valueBytes = null;
  let validityBytes = null;
  let seq = 0;
  let sigV2 = null;
  let cborData = null;
  try {
    while (pos < recordBytes.byteLength) {
      const tag2 = decodeVarint(recordBytes, pos);
      pos = tag2.nextOffset;
      const fieldNum = tag2.value >>> 3;
      const wireType = tag2.value & 7;
      if (wireType === 0) {
        let val = 0n;
        let shift = 0n;
        while (pos < recordBytes.byteLength) {
          const b = recordBytes[pos++];
          val |= BigInt(b & 127) << shift;
          if ((b & 128) === 0) break;
          shift += 7n;
        }
        if (fieldNum === 5) seq = Number(val);
      } else if (wireType === 2) {
        const len = decodeVarint(recordBytes, pos);
        pos = len.nextOffset;
        if (pos + len.value > recordBytes.byteLength) {
          return { ok: false, reason: "truncated protobuf field", ipnsName };
        }
        const slice = recordBytes.subarray(pos, pos + len.value);
        pos += len.value;
        if (fieldNum === 1) valueBytes = slice;
        else if (fieldNum === 4) validityBytes = slice;
        else if (fieldNum === 8) sigV2 = slice;
        else if (fieldNum === 9) cborData = slice;
      } else {
        return { ok: false, reason: `unsupported protobuf wire type ${wireType}`, ipnsName };
      }
    }
  } catch {
    return { ok: false, reason: "malformed IPNS protobuf", ipnsName };
  }
  if (!sigV2 || !cborData) {
    return { ok: false, reason: "missing required IPNS V2 fields (signatureV2, data)", ipnsName };
  }
  const pubKey = await subtle2.importKey(
    "raw",
    rawPub.buffer.slice(rawPub.byteOffset, rawPub.byteOffset + rawPub.byteLength),
    "Ed25519",
    false,
    ["verify"]
  );
  const sigInput = concatBytes([textEncoder.encode("ipns-signature:"), cborData]);
  const valid = await subtle2.verify(
    "Ed25519",
    pubKey,
    sigV2.buffer.slice(sigV2.byteOffset, sigV2.byteOffset + sigV2.byteLength),
    sigInput.buffer.slice(sigInput.byteOffset, sigInput.byteOffset + sigInput.byteLength)
  );
  if (!valid) {
    return { ok: false, reason: "IPNS V2 Ed25519 signature invalid", ipnsName };
  }
  let cborMap;
  try {
    cborMap = decodeCborMap(cborData);
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "malformed IPNS V2 CBOR data", ipnsName };
  }
  if (options?.requireSignedFields && (!(cborMap.Value instanceof Uint8Array) || !(cborMap.Validity instanceof Uint8Array) || cborMap.ValidityType !== 0 || !Number.isSafeInteger(cborMap.Sequence) || Number(cborMap.Sequence) < 0)) {
    return { ok: false, reason: "missing or invalid signed IPNS value, sequence or end of life", ipnsName };
  }
  const cborVal = cborMap.Value;
  const effectiveValueBytes = cborVal instanceof Uint8Array ? cborVal : typeof cborVal === "string" ? textEncoder.encode(cborVal) : valueBytes;
  if (!effectiveValueBytes) {
    return { ok: false, reason: "missing Value in IPNS V2 record", ipnsName };
  }
  const cborSeq = typeof cborMap.Sequence === "number" ? cborMap.Sequence : seq;
  const cborValidity = cborMap.Validity;
  const validity = cborValidity instanceof Uint8Array ? new TextDecoder().decode(cborValidity) : typeof cborValidity === "string" ? cborValidity : validityBytes ? new TextDecoder().decode(validityBytes) : void 0;
  const value = new TextDecoder().decode(effectiveValueBytes);
  let embeddedBytes;
  if (value.startsWith("/ipfs/bafkq")) {
    try {
      embeddedBytes = decodeIdentityCidV1(value.slice("/ipfs/".length));
    } catch {
      return { ok: false, reason: "malformed embedded identity-CIDv1 in IPNS value", ipnsName };
    }
  }
  return {
    ok: true,
    reason: "ok",
    ipnsName,
    value,
    sequence: cborSeq,
    validity,
    embeddedBytes
  };
}
var BASE32_ALPHABET, BASE32_LOOKUP, MULTICODEC_RAW, DELEGATED_PUT_RETRYABLE_STATUSES, DELEGATED_PUT_DEFAULT_MAX_ATTEMPTS, DELEGATED_PUT_DEFAULT_BASE_DELAY_MS, DELEGATED_PUT_MAX_RETRY_AFTER_SECONDS, DELEGATED_PUT_TYPE_ERROR_DEFAULT_MAX_ATTEMPTS, DEFAULT_GATEWAY_429_COOLDOWN_MS, MAX_GATEWAY_COOLDOWN_MS, DEFAULT_OPAQUE_NETWORK_COOLDOWN_MS, MAX_OPAQUE_NETWORK_COOLDOWN_MS, TransportFailureError, gatewayCooldownUntilMs, routeFailureCount, scopePolicyDenials, textEncoder, MULTICODEC_LIBP2P_KEY, MULTIHASH_IDENTITY;
var init_verdantOpenTransport = __esm({
  "src/engine/verdantOpenTransport.ts"() {
    BASE32_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567";
    BASE32_LOOKUP = new Map(
      Array.from(BASE32_ALPHABET).map((ch, idx) => [ch, idx])
    );
    MULTICODEC_RAW = 85;
    DELEGATED_PUT_RETRYABLE_STATUSES = /* @__PURE__ */ new Set([408, 425, 429, 502, 503, 504]);
    DELEGATED_PUT_DEFAULT_MAX_ATTEMPTS = 4;
    DELEGATED_PUT_DEFAULT_BASE_DELAY_MS = 350;
    DELEGATED_PUT_MAX_RETRY_AFTER_SECONDS = 15;
    DELEGATED_PUT_TYPE_ERROR_DEFAULT_MAX_ATTEMPTS = 2;
    DEFAULT_GATEWAY_429_COOLDOWN_MS = 6e4;
    MAX_GATEWAY_COOLDOWN_MS = 24 * 60 * 60 * 1e3;
    DEFAULT_OPAQUE_NETWORK_COOLDOWN_MS = 3e4;
    MAX_OPAQUE_NETWORK_COOLDOWN_MS = 3e5;
    TransportFailureError = class extends Error {
      constructor(message, detail) {
        super(message);
        this.name = "TransportFailureError";
        this.detail = detail;
      }
    };
    gatewayCooldownUntilMs = /* @__PURE__ */ new Map();
    routeFailureCount = /* @__PURE__ */ new Map();
    scopePolicyDenials = /* @__PURE__ */ new Map();
    textEncoder = new TextEncoder();
    MULTICODEC_LIBP2P_KEY = 114;
    MULTIHASH_IDENTITY = 0;
  }
});

// src/engine/verdantGatewayRegistry.ts
function evaluateGatewayReleaseDecision(facts) {
  return facts.independentWritersSufficient ? "eligible" : "refuseSingleWriter";
}
function evaluateGatewayRouteDecision(facts) {
  if (facts.scopeDenied) return "deny";
  if (facts.routeAuthorized && facts.operationSupported && facts.cooldownElapsed) return "eligible";
  return "skip";
}
function evaluateGatewaySendDecision(facts) {
  if (facts.scopeDenied) return "deny";
  if (facts.audienceChanged) return "holdForAudience";
  if (facts.allRecipientReceipts) return "complete";
  if (facts.claimHeldElsewhere) return "waitForClaim";
  if (facts.matchingHeadVerified) return "awaitRecipientReceipts";
  if (facts.headOutcomeUnknown) return "reconcileHead";
  if (facts.writerReady && facts.dependencyMissing) return "retryDependencies";
  if (facts.writerReady) return "requestMailboxPublication";
  return "keepQueued";
}
function evaluateGatewayDirectRecipientDecision(facts) {
  if (facts.scopeDenied) return "deny";
  if (facts.audienceChanged) return "holdForAudience";
  if (facts.outsideOriginalAudience) return "deny";
  if (facts.verifiedReceipt) return "settled";
  if (facts.directClaimHeldElsewhere) return "waitForDirectClaim";
  if (facts.transportAccepted && facts.receiptWaitActive) return "awaitVerifiedReceipt";
  if (facts.routeAuthorized && facts.routeCapable && facts.routeReachable && facts.cooldownElapsed) {
    return "claimDirectRecipient";
  }
  return "keepPending";
}
function evaluateGatewayMailboxDecision(facts) {
  if (facts.otherEventReserved) return "waitForMailbox";
  if (facts.verifiedCommittedRecord) return "commitCheckpointAndRelease";
  if (facts.verifiedSafeCurrentParent && facts.priorAttemptFenced && facts.reservedRecordSuperseded) {
    return "reprepareSameEventUnderReservation";
  }
  if (facts.outcomeUnknown && facts.verifiedSafeCurrentParent && facts.sameReservedRecord) {
    return "retryIdenticalRecordUnderReservation";
  }
  if (facts.outcomeUnknown) return "keepReservationAndReconcile";
  if (facts.reservationOwned && facts.preparedBytesPersisted) return "publishReservedRecord";
  if (facts.reservationOwned) return "prepareReservedRecord";
  return "reserveAndReadVerifiedParent";
}
function normalizeTransportRouteUrl(rawUrl) {
  return rawUrl.trim().replace(/\/+$/, "");
}
function canonicalFailureDomainForRoute(route, byId) {
  let target = route;
  const visited = /* @__PURE__ */ new Set();
  while (target.aliasOf && !visited.has(target.id)) {
    visited.add(target.id);
    const next = byId.get(target.aliasOf);
    if (!next) break;
    target = next;
  }
  if (typeof target.failureDomain === "string" && target.failureDomain.trim()) {
    return target.failureDomain.trim().toLowerCase();
  }
  if (typeof target.operator === "string" && target.operator.trim()) {
    return `operator:${target.operator.trim().toLowerCase()}`;
  }
  try {
    return `host:${new URL(target.url).hostname.toLowerCase()}`;
  } catch {
    return `raw:${normalizeTransportRouteUrl(target.url).toLowerCase()}`;
  }
}
function qualifyReleaseIpnsWriters(routes, opts) {
  const minIndependentWriters = Math.max(2, opts?.minIndependentWriters ?? DEFAULT_MIN_INDEPENDENT_WRITERS);
  const byId = new Map(routes.map((r) => [r.id, r]));
  const distinctDomains = /* @__PURE__ */ new Set();
  const qualifiedWriters = [];
  let readOnlyOrUncapableCount = 0;
  let aliasCollapsedCount = 0;
  for (const r of routes) {
    const canWriteIpns = r.authorized !== false && r.policyAllowed !== false && (r.kind === "delegated-routing" || r.kind === "open-mailbox") && Array.isArray(r.operations) && r.operations.includes("ipns:write") && r.evidencedWrite === true;
    if (!canWriteIpns) {
      readOnlyOrUncapableCount += 1;
      continue;
    }
    const domain = canonicalFailureDomainForRoute(r, byId);
    if (distinctDomains.has(domain)) {
      aliasCollapsedCount += 1;
      continue;
    }
    distinctDomains.add(domain);
    qualifiedWriters.push(r);
  }
  const distinctFailureDomains = Array.from(distinctDomains);
  const decision = evaluateGatewayReleaseDecision({
    independentWritersSufficient: distinctFailureDomains.length >= minIndependentWriters
  });
  if (decision === "refuseSingleWriter") {
    return {
      ok: false,
      decision,
      code: "ERR_SINGLE_HOST_DEPENDENCY",
      reason: `refused ERR_SINGLE_HOST_DEPENDENCY: found ${distinctFailureDomains.length} independent authorized IPNS writer domain(s) (need >= ${minIndependentWriters}; read-only/un-evidenced=${readOnlyOrUncapableCount}, same-domain aliases=${aliasCollapsedCount})`,
      minIndependentWriters,
      distinctFailureDomains,
      qualifiedWriters,
      readOnlyOrUncapableCount,
      aliasCollapsedCount
    };
  }
  return {
    ok: true,
    decision,
    minIndependentWriters,
    distinctFailureDomains,
    qualifiedWriters,
    readOnlyOrUncapableCount,
    aliasCollapsedCount
  };
}
function selectEligibleIpnsWriters(routes, opts) {
  const nowMs = opts?.nowMs ?? Date.now();
  const op = opts?.operation ?? "ipns:write";
  const eligible = [];
  const skipped = [];
  let anyScopeDenied = false;
  for (const route of routes) {
    const scopeReason = route.policyAllowed === false ? "policy-disabled" : getScopePolicyDenialReason(route.url, route.throttleScope);
    const scopeDenied = scopeReason !== null;
    if (scopeDenied) anyScopeDenied = true;
    const cooldownMs = getRouteCooldownRemainingMs(route.url, route.throttleScope, nowMs);
    const decision = evaluateGatewayRouteDecision({
      scopeDenied,
      routeAuthorized: route.authorized !== false,
      operationSupported: Array.isArray(route.operations) && route.operations.includes(op) && (op !== "ipns:write" || route.evidencedWrite !== false),
      cooldownElapsed: cooldownMs <= 0
    });
    if (decision === "eligible") {
      eligible.push(route);
    } else {
      skipped.push({
        route,
        decision,
        cooldownRemainingMs: cooldownMs,
        reason: scopeDenied ? `scope denied (${scopeReason})` : cooldownMs > 0 ? `cooldown active (${Math.ceil(cooldownMs / 1e3)}s remaining)` : "unauthorized or unsupported operation"
      });
    }
  }
  return { eligible, skipped, scopeDenied: anyScopeDenied && eligible.length === 0 };
}
function ipnsRecordReadUrl(routingBase, ipnsName, via = IPNS_READ_VIA_BROWSER) {
  return `${routingBase.replace(/\/+$/, "")}/routing/v1/ipns/${encodeURIComponent(ipnsName)}?via=${encodeURIComponent(via)}`;
}
function ipnsHeadReadUrl(routingBase, ipnsName, via = IPNS_READ_VIA_BROWSER, nowMs = Date.now()) {
  return `${ipnsRecordReadUrl(routingBase, ipnsName, via)}&w=${Math.floor(nowMs / IPNS_HEAD_WINDOW_MS)}`;
}
function parseModelTransportRoutes() {
  const rawList = verdant_bootstrap_default.transportRoutes;
  if (!Array.isArray(rawList)) return [];
  return rawList.filter((r) => Boolean(r && typeof r.url === "string" && r.url.trim()));
}
function resolveBootstrapIpnsWriteRoutes(customRoutes) {
  const out = [];
  const seen = /* @__PURE__ */ new Set();
  const pushRoute = (r) => {
    const key = normalizeTransportRouteUrl(r.url);
    if (!key || seen.has(key)) return;
    seen.add(key);
    out.push({ ...r, url: key });
  };
  for (const item of customRoutes ?? []) {
    if (typeof item === "string") {
      const clean = normalizeTransportRouteUrl(item);
      if (!clean) continue;
      let domain = clean;
      try {
        domain = `host:${new URL(clean).hostname.toLowerCase()}`;
      } catch {
      }
      pushRoute({
        id: `custom-${out.length}`,
        url: clean,
        kind: "delegated-routing",
        operations: ["ipns:read", "ipns:write"],
        failureDomain: domain,
        throttleScope: `scope:${domain}`,
        evidencedWrite: true,
        authorized: true,
        policyAllowed: true
      });
    } else if (item && typeof item.url === "string") {
      pushRoute(item);
    }
  }
  for (const r of MODEL_TRANSPORT_ROUTES) {
    if ((r.kind === "delegated-routing" || r.kind === "open-mailbox") && r.operations.includes("ipns:write")) {
      pushRoute(r);
    }
  }
  return out;
}
var RFC8032_TEST1_PUBLIC_KEY, DEFAULT_MIN_INDEPENDENT_WRITERS, IPNS_READ_VIA_BROWSER, IPNS_READ_VIA_HOST, IPNS_HEAD_WINDOW_MS, MODEL_TRANSPORT_ROUTES, DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL, DEFAULT_BOOTSTRAP_TRUSTLESS_GATEWAY_URL, DEFAULT_VERDANT_GATEWAYS;
var init_verdantGatewayRegistry = __esm({
  "src/engine/verdantGatewayRegistry.ts"() {
    init_prismIpnsRead();
    init_verdant_bootstrap();
    init_verdantLiveUpdater();
    init_verdantOpenTransport();
    RFC8032_TEST1_PUBLIC_KEY = new Uint8Array(
      "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a".match(/../g).map((h) => parseInt(h, 16))
    );
    DEFAULT_MIN_INDEPENDENT_WRITERS = 2;
    IPNS_READ_VIA_BROWSER = "verdantui";
    IPNS_READ_VIA_HOST = "verdant-mcp";
    IPNS_HEAD_WINDOW_MS = 3e4;
    MODEL_TRANSPORT_ROUTES = Object.freeze(parseModelTransportRoutes());
    DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL = (() => {
      const firstWriter = MODEL_TRANSPORT_ROUTES.find(
        (r) => r.kind === "delegated-routing" && r.operations.includes("ipns:write")
      );
      return normalizeTransportRouteUrl(firstWriter?.url ?? "");
    })();
    DEFAULT_BOOTSTRAP_TRUSTLESS_GATEWAY_URL = (() => {
      const firstRead = MODEL_TRANSPORT_ROUTES.find((r) => r.kind === "trustless-gateway");
      return normalizeTransportRouteUrl(firstRead?.url ?? "");
    })();
    DEFAULT_VERDANT_GATEWAYS = Object.freeze(
      MODEL_TRANSPORT_ROUTES.filter(
        (r) => r.kind === "app-site" || r.kind === "trustless-gateway" || r.kind === "delegated-routing"
      ).map((r) => ({
        id: r.id,
        label: r.label ?? r.id,
        url: normalizeTransportRouteUrl(r.url),
        kind: r.kind,
        builtIn: true
      }))
    );
  }
});

// src/engine/studioGeneratorCatalog.ts
function rotr32(x, n) {
  return (x >>> n | x << 32 - n) >>> 0;
}
function g(state, a, b, c, d, mx, my) {
  state[a] = state[a] + state[b] + mx >>> 0;
  state[d] = rotr32(state[d] ^ state[a], 16);
  state[c] = state[c] + state[d] >>> 0;
  state[b] = rotr32(state[b] ^ state[c], 12);
  state[a] = state[a] + state[b] + my >>> 0;
  state[d] = rotr32(state[d] ^ state[a], 8);
  state[c] = state[c] + state[d] >>> 0;
  state[b] = rotr32(state[b] ^ state[c], 7);
}
function round(state, m) {
  g(state, 0, 4, 8, 12, m[0], m[1]);
  g(state, 1, 5, 9, 13, m[2], m[3]);
  g(state, 2, 6, 10, 14, m[4], m[5]);
  g(state, 3, 7, 11, 15, m[6], m[7]);
  g(state, 0, 5, 10, 15, m[8], m[9]);
  g(state, 1, 6, 11, 12, m[10], m[11]);
  g(state, 2, 7, 8, 13, m[12], m[13]);
  g(state, 3, 4, 9, 14, m[14], m[15]);
}
function compress(cv, blockWords, counter, blockLen, flags) {
  const state = new Uint32Array([
    cv[0],
    cv[1],
    cv[2],
    cv[3],
    cv[4],
    cv[5],
    cv[6],
    cv[7],
    BLAKE3_IV[0],
    BLAKE3_IV[1],
    BLAKE3_IV[2],
    BLAKE3_IV[3],
    Number(counter & 0xffffffffn),
    Number(counter >> 32n & 0xffffffffn),
    blockLen >>> 0,
    flags >>> 0
  ]);
  const m = new Uint32Array(blockWords);
  const next = new Uint32Array(16);
  for (let r = 0; r < 7; r++) {
    round(state, m);
    if (r < 6) {
      for (let i = 0; i < 16; i++) next[i] = m[BLAKE3_MSG_PERM[i]];
      m.set(next);
    }
  }
  for (let i = 0; i < 8; i++) {
    state[i] = (state[i] ^ state[i + 8]) >>> 0;
    state[i + 8] = (state[i + 8] ^ cv[i]) >>> 0;
  }
  return state;
}
function bytesToWords(block2) {
  const words2 = new Uint32Array(16);
  const view = new DataView(block2.buffer, block2.byteOffset, block2.byteLength);
  for (let i = 0; i < 16; i++) {
    words2[i] = view.getUint32(i * 4, true);
  }
  return words2;
}
function blake3Hex(input) {
  const bytes = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const cvStack = [];
  let chunkCounter = 0n;
  const parentCv = (left, right) => {
    const words2 = new Uint32Array(16);
    words2.set(left, 0);
    words2.set(right, 8);
    return compress(BLAKE3_IV, words2, 0n, 64, PARENT).subarray(0, 8);
  };
  let offset = 0;
  let lastChunkCv = new Uint32Array(BLAKE3_IV);
  let lastBlockWords = new Uint32Array(16);
  let lastBlockLen = 0;
  let lastFlags = CHUNK_START | CHUNK_END;
  const totalChunks = Math.max(1, Math.ceil(bytes.byteLength / 1024));
  for (let c = 0; c < totalChunks; c++) {
    const chunkEnd = Math.min(offset + 1024, bytes.byteLength);
    const chunk = bytes.subarray(offset, chunkEnd);
    offset = chunkEnd;
    let cv = new Uint32Array(BLAKE3_IV);
    const numBlocks = Math.max(1, Math.ceil(chunk.byteLength / 64));
    for (let b = 0; b < numBlocks; b++) {
      const start = b * 64;
      const end = Math.min(start + 64, chunk.byteLength);
      const padded = new Uint8Array(64);
      padded.set(chunk.subarray(start, end));
      const words2 = bytesToWords(padded);
      let flags = 0;
      if (b === 0) flags |= CHUNK_START;
      if (b === numBlocks - 1) flags |= CHUNK_END;
      if (c === totalChunks - 1 && b === numBlocks - 1) {
        lastChunkCv = cv;
        lastBlockWords = words2;
        lastBlockLen = end - start;
        lastFlags = flags;
      } else {
        cv = new Uint32Array(compress(cv, words2, chunkCounter, end - start, flags).subarray(0, 8));
      }
    }
    if (c < totalChunks - 1) {
      let newCv = cv;
      let total = chunkCounter + 1n;
      while ((total & 1n) === 0n) {
        const left = cvStack.pop();
        newCv = new Uint32Array(parentCv(left, newCv));
        total >>= 1n;
      }
      cvStack.push(newCv);
      chunkCounter += 1n;
    }
  }
  let outWords;
  if (cvStack.length === 0) {
    outWords = compress(lastChunkCv, lastBlockWords, chunkCounter, lastBlockLen, lastFlags | ROOT).subarray(0, 8);
  } else {
    let right = new Uint32Array(
      compress(lastChunkCv, lastBlockWords, chunkCounter, lastBlockLen, lastFlags).subarray(0, 8)
    );
    while (cvStack.length > 1) {
      const left2 = cvStack.pop();
      right = new Uint32Array(parentCv(left2, right));
    }
    const left = cvStack.pop();
    const words2 = new Uint32Array(16);
    words2.set(left, 0);
    words2.set(right, 8);
    outWords = compress(BLAKE3_IV, words2, 0n, 64, PARENT | ROOT).subarray(0, 8);
  }
  const outBytes = new Uint8Array(32);
  const view = new DataView(outBytes.buffer);
  for (let i = 0; i < 8; i++) view.setUint32(i * 4, outWords[i], true);
  return Array.from(outBytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
function blake3Digest(input) {
  return `blake3:${blake3Hex(input)}`;
}
function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((v) => canonicalJson(v)).join(",")}]`;
  const entries = Object.entries(value).sort(
    ([a], [b]) => a < b ? -1 : a > b ? 1 : 0
  );
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(",")}}`;
}
var BLAKE3_IV, BLAKE3_MSG_PERM, CHUNK_START, CHUNK_END, PARENT, ROOT;
var init_studioGeneratorCatalog = __esm({
  "src/engine/studioGeneratorCatalog.ts"() {
    BLAKE3_IV = new Uint32Array([
      1779033703,
      3144134277,
      1013904242,
      2773480762,
      1359893119,
      2600822924,
      528734635,
      1541459225
    ]);
    BLAKE3_MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    CHUNK_START = 1;
    CHUNK_END = 2;
    PARENT = 4;
    ROOT = 8;
  }
});

// src/engine/verdantAccessControl.ts
var verdantAccessControl_exports = {};
__export(verdantAccessControl_exports, {
  CONTACT_INVITE_SCHEMA: () => CONTACT_INVITE_SCHEMA,
  CONTACT_RETURN_ACK_SCHEMA: () => CONTACT_RETURN_ACK_SCHEMA,
  PERMISSION_GRANT_SCHEMA: () => PERMISSION_GRANT_SCHEMA,
  buildActivityStreamsAudience: () => buildActivityStreamsAudience,
  createContactInviteCard: () => createContactInviteCard,
  createContactReturnAck: () => createContactReturnAck,
  createSignedPermissionGrant: () => createSignedPermissionGrant,
  encodeContactInviteUrl: () => encodeContactInviteUrl,
  evaluateHelperAccess: () => evaluateHelperAccess,
  generateFreshDeviceSyncTopic: () => generateFreshDeviceSyncTopic,
  isActorInAudience: () => isActorInAudience,
  parseContactInviteFromHash: () => parseContactInviteFromHash,
  prismIdBindsKey: () => prismIdBindsKey,
  prismIdMatchesP256Key: () => prismIdMatchesP256Key,
  prismIdMatchesP256KeySync: () => prismIdMatchesP256KeySync,
  sha256HexSync: () => sha256HexSync,
  verifyContactInviteCard: () => verifyContactInviteCard,
  verifyContactReturnAck: () => verifyContactReturnAck
});
function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}
function hexToBytes(hex3) {
  const clean = hex3.trim().toLowerCase();
  if (!/^[0-9a-f]+$/.test(clean) || clean.length % 2 !== 0) {
    throw new Error("invalid hex encoding");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
function toBase64Url(text) {
  const bytes = new TextEncoder().encode(text);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}
function fromBase64Url(b64u2) {
  const padded = b64u2.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((b64u2.length + 3) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}
async function signPayload(identity, payload) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    throw new Error("refused: SubtleCrypto unavailable for signing");
  }
  const canonical = canonicalJson(payload);
  const digest = blake3Digest(canonical);
  const privateKey = await subtle2.importKey(
    "jwk",
    identity.privateKeyJwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const sig = new Uint8Array(
    await subtle2.sign(
      { name: "ECDSA", hash: "SHA-256" },
      privateKey,
      new TextEncoder().encode(digest)
    )
  );
  return { digest, signatureHex: bytesToHex(sig) };
}
async function verifySignature(publicKeyJwk, digest, signatureHex) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) return false;
  try {
    const verifyKey = await subtle2.importKey(
      "jwk",
      { kty: "EC", crv: "P-256", x: publicKeyJwk.x, y: publicKeyJwk.y, ext: true },
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    const sigBytes = hexToBytes(signatureHex);
    const sigBuf = sigBytes.buffer.slice(sigBytes.byteOffset, sigBytes.byteOffset + sigBytes.byteLength);
    return await subtle2.verify(
      { name: "ECDSA", hash: "SHA-256" },
      verifyKey,
      sigBuf,
      new TextEncoder().encode(digest)
    );
  } catch {
    return false;
  }
}
function sha256HexSync(input) {
  const bytes = new TextEncoder().encode(input);
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 128;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 4294967296), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);
  let h0 = 1779033703;
  let h1 = 3144134277;
  let h2 = 1013904242;
  let h3 = 2773480762;
  let h4 = 1359893119;
  let h5 = 2600822924;
  let h6 = 528734635;
  let h7 = 1541459225;
  const w = new Uint32Array(64);
  const rotr2 = (v, n) => v >>> n | v << 32 - n;
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(offset + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr2(w[i - 15], 7) ^ rotr2(w[i - 15], 18) ^ w[i - 15] >>> 3;
      const s1 = rotr2(w[i - 2], 17) ^ rotr2(w[i - 2], 19) ^ w[i - 2] >>> 10;
      w[i] = w[i - 16] + s0 + w[i - 7] + s1 >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g2 = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr2(e, 6) ^ rotr2(e, 11) ^ rotr2(e, 25);
      const ch = e & f ^ ~e & g2;
      const temp1 = h + S1 + ch + SHA256_K[i] + w[i] >>> 0;
      const S0 = rotr2(a, 2) ^ rotr2(a, 13) ^ rotr2(a, 22);
      const maj = a & b ^ a & c ^ b & c;
      const temp2 = S0 + maj >>> 0;
      h = g2;
      g2 = f;
      f = e;
      e = d + temp1 >>> 0;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2 >>> 0;
    }
    h0 = h0 + a >>> 0;
    h1 = h1 + b >>> 0;
    h2 = h2 + c >>> 0;
    h3 = h3 + d >>> 0;
    h4 = h4 + e >>> 0;
    h5 = h5 + f >>> 0;
    h6 = h6 + g2 >>> 0;
    h7 = h7 + h >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7].map((v) => v.toString(16).padStart(8, "0")).join("");
}
function prismIdMatchesP256KeySync(prismId, jwk) {
  if (typeof jwk?.x !== "string" || !jwk.x.length || typeof jwk?.y !== "string" || !jwk.y.length) {
    return false;
  }
  const match = /^prism:(?:[a-z0-9-]+-)?([0-9a-f]{8})$/i.exec(prismId.trim());
  if (!match) return false;
  const fp = sha256HexSync(JSON.stringify({ x: jwk.x, y: jwk.y })).slice(0, 8);
  return match[1].toLowerCase() === fp;
}
async function prismIdMatchesP256Key(prismId, jwk) {
  return prismIdMatchesP256KeySync(prismId, jwk);
}
async function createContactInviteCard(identity, options) {
  const now = Date.now();
  const ttlMs = Math.max(1, options.ttlHours ?? 72) * 36e5;
  const randBytes = new Uint8Array(8);
  globalThis.crypto.getRandomValues(randBytes);
  const inviteId = `inv-${bytesToHex(randBytes)}`;
  const unsigned = {
    schema: CONTACT_INVITE_SCHEMA,
    "@type": "Card",
    version: "1.0",
    uid: identity.prismId,
    inviteId,
    ...options.inReplyTo?.trim() ? { inReplyTo: options.inReplyTo.trim() } : {},
    kind: options.kind ?? "human",
    name: { full: options.displayName.trim() || identity.prismId },
    ...options.handle?.trim() ? { handle: options.handle.trim() } : {},
    ...options.note?.trim() ? { note: options.note.trim().slice(0, 160) } : {},
    ...options.ipnsMailbox && /^k51[0-9a-z]{50,70}$/.test(options.ipnsMailbox) ? { ipnsMailbox: options.ipnsMailbox } : {},
    onlineServices: {
      verdant: {
        service: "verdant",
        user: identity.prismId
      }
    },
    cryptoKeys: {
      p256: identity.publicKeyJwk
    },
    issuedAt: new Date(now).toISOString(),
    expiresAt: new Date(now + ttlMs).toISOString()
  };
  const { digest, signatureHex } = await signPayload(identity, unsigned);
  return {
    ...unsigned,
    digest,
    signatureHex
  };
}
function encodeContactInviteUrl(baseUrl, card) {
  const cleanBase = baseUrl.split("#")[0];
  const encoded = toBase64Url(JSON.stringify(card));
  return `${cleanBase}#contact-invite=${encoded}`;
}
async function verifyContactInviteCard(raw, nowMs = Date.now()) {
  if (!raw || typeof raw !== "object") {
    return { ok: false, reason: "refused: contact invite must be a JSON object" };
  }
  const obj = raw;
  if ("syncTopic" in obj || "relayUrl" in obj || "threadId" in obj || "spaceId" in obj) {
    return {
      ok: false,
      reason: "refused: contact invite must carry only an Address Book card (no sync channel or resource grants)"
    };
  }
  if (obj.schema !== CONTACT_INVITE_SCHEMA || obj["@type"] !== "Card" || obj.version !== "1.0") {
    return { ok: false, reason: "refused: unsupported contact invite card schema" };
  }
  const card = raw;
  if (!card.uid?.startsWith("prism:") || !card.inviteId || !card.cryptoKeys?.p256) {
    return { ok: false, reason: "refused: contact invite missing Prism ID or public key" };
  }
  if (card.inReplyTo !== void 0 && !(typeof card.inReplyTo === "string" && /^inv-[0-9a-f]{8,32}$/.test(card.inReplyTo))) {
    return { ok: false, reason: "refused: contact invite inReplyTo must be a valid inviteId" };
  }
  const keyBound = await prismIdMatchesP256Key(card.uid, card.cryptoKeys.p256);
  if (!keyBound) {
    return {
      ok: false,
      reason: "refused ERR_CONTACT_KEY_MISMATCH: contact invite Prism ID does not match its P-256 public key"
    };
  }
  if (card.ipnsMailbox !== void 0 && !(typeof card.ipnsMailbox === "string" && /^k51[0-9a-z]{50,70}$/.test(card.ipnsMailbox))) {
    return { ok: false, reason: "refused: contact invite mailbox must be a k51 IPNS name" };
  }
  const expMs = Date.parse(card.expiresAt);
  if (!Number.isFinite(expMs) || expMs < nowMs) {
    return { ok: false, reason: "refused: contact invite has expired" };
  }
  const { digest, signatureHex, ...unsigned } = card;
  const expectedDigest = blake3Digest(canonicalJson(unsigned));
  if (digest !== expectedDigest) {
    return { ok: false, reason: "refused: contact invite digest mismatch" };
  }
  const sigOk = await verifySignature(card.cryptoKeys.p256, digest, signatureHex);
  if (!sigOk) {
    return { ok: false, reason: "refused: contact invite signature failed verification" };
  }
  return { ok: true, card };
}
async function parseContactInviteFromHash(hash, nowMs = Date.now()) {
  const clean = hash.replace(/^#/, "");
  const params = new URLSearchParams(clean);
  const encoded = params.get("contact-invite");
  if (!encoded) return null;
  try {
    const parsed = JSON.parse(fromBase64Url(encoded));
    return await verifyContactInviteCard(parsed, nowMs);
  } catch (err) {
    return {
      ok: false,
      reason: `refused: malformed contact invite link (${err instanceof Error ? err.message : String(err)})`
    };
  }
}
async function createSignedPermissionGrant(humanIdentity, params) {
  const delegate = params.delegatePrismId.trim();
  if (!delegate.startsWith("prism:") || delegate === humanIdentity.prismId) {
    throw new Error("refused: delegatePrismId must be a distinct Prism ID");
  }
  const caps = Array.from(
    new Set(params.capabilities.filter((c) => VALID_CAPABILITIES.has(c)))
  ).sort();
  const rand = new Uint8Array(6);
  globalThis.crypto.getRandomValues(rand);
  const unsigned = {
    schema: PERMISSION_GRANT_SCHEMA,
    grantId: `grt-${bytesToHex(rand)}`,
    delegatorPrismId: humanIdentity.prismId,
    delegatePrismId: delegate,
    resourceKind: params.resourceKind,
    resourceId: params.resourceId.trim(),
    capabilities: caps,
    grantedAt: (/* @__PURE__ */ new Date()).toISOString(),
    ...params.expiresAt ? { expiresAt: params.expiresAt } : {},
    publicKeyJwk: humanIdentity.publicKeyJwk
  };
  const { digest, signatureHex } = await signPayload(humanIdentity, unsigned);
  return {
    ...unsigned,
    digest,
    signatureHex
  };
}
function evaluateHelperAccess(grants, query) {
  const now = query.nowMs ?? Date.now();
  for (const g2 of grants) {
    if (g2.revokedAt) continue;
    if (g2.expiresAt && Date.parse(g2.expiresAt) < now) continue;
    if (g2.delegatePrismId !== query.delegatePrismId) continue;
    if (g2.resourceKind !== query.resourceKind) continue;
    if (g2.resourceId !== query.resourceId) continue;
    if (g2.capabilities.includes(query.capability)) {
      return {
        allowed: true,
        grantId: g2.grantId,
        reason: `granted by ${g2.grantId}`
      };
    }
  }
  return {
    allowed: false,
    reason: `refused: helper ${query.delegatePrismId} lacks "${query.capability}" grant on ${query.resourceKind}:${query.resourceId}`
  };
}
function buildActivityStreamsAudience(params) {
  const owner = params.ownerPrismId;
  if (params.scope === "private") {
    return { to: [owner], cc: [], bto: [], bcc: [] };
  }
  const direct = Array.from(/* @__PURE__ */ new Set([owner, ...params.firstDegreeMembers ?? []]));
  if (params.scope === "first-degree") {
    return { to: direct, cc: [], bto: [], bcc: [] };
  }
  const indirect = Array.from(
    new Set((params.secondDegreeMembers ?? []).filter((id) => !direct.includes(id)))
  );
  return { to: direct, cc: indirect, bto: [], bcc: [] };
}
function isActorInAudience(actorPrismId, audience) {
  return audience.to.includes(actorPrismId) || audience.cc.includes(actorPrismId) || audience.bto.includes(actorPrismId) || audience.bcc.includes(actorPrismId);
}
async function createContactReturnAck(inviterIdentity, params) {
  const unsigned = {
    schema: CONTACT_RETURN_ACK_SCHEMA,
    issuerPrismId: inviterIdentity.prismId,
    peerPrismId: params.peerPrismId.trim(),
    inviteId: params.inviteId.trim(),
    returnInviteId: params.returnInviteId.trim(),
    acknowledgedAt: (/* @__PURE__ */ new Date()).toISOString(),
    publicKeyJwk: inviterIdentity.publicKeyJwk
  };
  const { digest, signatureHex } = await signPayload(inviterIdentity, unsigned);
  return {
    ...unsigned,
    digest,
    signatureHex
  };
}
async function verifyContactReturnAck(raw) {
  if (!raw || typeof raw !== "object") {
    return { ok: false, reason: "refused: contact return ack must be a JSON object" };
  }
  const ack = raw;
  if (ack.schema !== CONTACT_RETURN_ACK_SCHEMA) {
    return { ok: false, reason: "refused: unsupported contact return ack schema" };
  }
  if (!ack.issuerPrismId?.startsWith("prism:") || !ack.peerPrismId?.startsWith("prism:") || !/^inv-[0-9a-f]{8,32}$/.test(ack.inviteId || "") || !/^inv-[0-9a-f]{8,32}$/.test(ack.returnInviteId || "") || !ack.publicKeyJwk) {
    return { ok: false, reason: "refused: contact return ack missing required fields" };
  }
  if (!prismIdMatchesP256KeySync(ack.issuerPrismId, ack.publicKeyJwk)) {
    return {
      ok: false,
      reason: "refused ERR_CONTACT_KEY_MISMATCH: contact return ack issuerPrismId does not match public key"
    };
  }
  const { digest, signatureHex, ...unsigned } = ack;
  const expectedDigest = blake3Digest(canonicalJson(unsigned));
  if (digest !== expectedDigest) {
    return { ok: false, reason: "refused: contact return ack digest mismatch" };
  }
  const sigOk = await verifySignature(ack.publicKeyJwk, digest, signatureHex);
  if (!sigOk) {
    return { ok: false, reason: "refused: contact return ack signature failed verification" };
  }
  return { ok: true, ack };
}
function generateFreshDeviceSyncTopic() {
  const bytes = new Uint8Array(12);
  globalThis.crypto.getRandomValues(bytes);
  return `prism-sync-${bytesToHex(bytes)}`;
}
var CONTACT_INVITE_SCHEMA, CONTACT_RETURN_ACK_SCHEMA, PERMISSION_GRANT_SCHEMA, VALID_CAPABILITIES, SHA256_K, prismIdBindsKey;
var init_verdantAccessControl = __esm({
  "src/engine/verdantAccessControl.ts"() {
    init_studioGeneratorCatalog();
    CONTACT_INVITE_SCHEMA = "verdant/contact-invite/1";
    CONTACT_RETURN_ACK_SCHEMA = "verdant/contact-return-ack/1";
    PERMISSION_GRANT_SCHEMA = "verdant/permission-grant/1";
    VALID_CAPABILITIES = /* @__PURE__ */ new Set([
      "read",
      "write",
      "share",
      "approve"
    ]);
    SHA256_K = new Uint32Array([
      1116352408,
      1899447441,
      3049323471,
      3921009573,
      961987163,
      1508970993,
      2453635748,
      2870763221,
      3624381080,
      310598401,
      607225278,
      1426881987,
      1925078388,
      2162078206,
      2614888103,
      3248222580,
      3835390401,
      4022224774,
      264347078,
      604807628,
      770255983,
      1249150122,
      1555081692,
      1996064986,
      2554220882,
      2821834349,
      2952996808,
      3210313671,
      3336571891,
      3584528711,
      113926993,
      338241895,
      666307205,
      773529912,
      1294757372,
      1396182291,
      1695183700,
      1986661051,
      2177026350,
      2456956037,
      2730485921,
      2820302411,
      3259730800,
      3345764771,
      3516065817,
      3600352804,
      4094571909,
      275423344,
      430227734,
      506948616,
      659060556,
      883997877,
      958139571,
      1322822218,
      1537002063,
      1747873779,
      1955562222,
      2024104815,
      2227730452,
      2361852424,
      2428436474,
      2756734187,
      3204031479,
      3329325298
    ]);
    prismIdBindsKey = prismIdMatchesP256Key;
  }
});

// src/generated/studio/history-walk.mjs
var init_history_walk = __esm({
  "src/generated/studio/history-walk.mjs"() {
  }
});

// src/generated/studio/history-envelope.mjs
function compress2(cv, m, counter, len, flags) {
  const v = new Uint32Array(16);
  v.set(cv);
  v.set(IV.subarray(0, 4), 8);
  v[12] = counter >>> 0;
  v[13] = Math.floor(counter / 4294967296) >>> 0;
  v[14] = len;
  v[15] = flags;
  const rot = (x, n) => x >>> n | x << 32 - n;
  const g2 = (a, b, c, d, x, y) => {
    v[a] = v[a] + v[b] + x >>> 0;
    v[d] = rot(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d] >>> 0;
    v[b] = rot(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + y >>> 0;
    v[d] = rot(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d] >>> 0;
    v[b] = rot(v[b] ^ v[c], 7);
  };
  let w = Uint32Array.from(m);
  for (let r = 0; r < 7; r++) {
    g2(0, 4, 8, 12, w[0], w[1]);
    g2(1, 5, 9, 13, w[2], w[3]);
    g2(2, 6, 10, 14, w[4], w[5]);
    g2(3, 7, 11, 15, w[6], w[7]);
    g2(0, 5, 10, 15, w[8], w[9]);
    g2(1, 6, 11, 12, w[10], w[11]);
    g2(2, 7, 8, 13, w[12], w[13]);
    g2(3, 4, 9, 14, w[14], w[15]);
    w = Uint32Array.from(PERM, (i) => w[i]);
  }
  for (let i = 0; i < 8; i++) {
    v[i] ^= v[i + 8];
    v[i + 8] ^= cv[i];
  }
  return v;
}
function blake3(bytes) {
  const stack = [];
  const chunks = Math.max(1, Math.ceil(bytes.length / 1024));
  let out;
  for (let c = 0; c < chunks; c++) {
    const start = c * 1024, end = Math.min(start + 1024, bytes.length), blocks = Math.max(1, Math.ceil((end - start) / 64));
    let cv = IV;
    for (let b = 0; b < blocks; b++) {
      const o2 = start + b * 64, len = Math.min(64, end - o2);
      let flags = (b === 0 ? CHUNK_START2 : 0) | (b === blocks - 1 ? CHUNK_END2 : 0);
      if (c === chunks - 1 && b === blocks - 1 && stack.length === 0) flags |= ROOT2;
      cv = compress2(cv, words(bytes, o2), c, len, flags).slice(0, 8);
    }
    if (c === chunks - 1) {
      out = cv;
      break;
    }
    let total = c + 1;
    while ((total & 1) === 0) {
      const left = stack.pop();
      const m = new Uint32Array(16);
      m.set(left);
      m.set(cv, 8);
      cv = compress2(IV, m, 0, 64, PARENT2).slice(0, 8);
      total >>= 1;
    }
    stack.push(cv);
  }
  while (stack.length) {
    const left = stack.pop();
    const m = new Uint32Array(16);
    m.set(left);
    m.set(out, 8);
    out = compress2(IV, m, 0, 64, PARENT2 | (stack.length === 0 ? ROOT2 : 0)).slice(0, 8);
  }
  const o = new Uint8Array(32);
  for (let i = 0; i < 32; i++) o[i] = out[i >> 2] >>> 8 * (i & 3) & 255;
  return Array.from(o, (x) => x.toString(16).padStart(2, "0")).join("");
}
function ambiguous(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a.charCodeAt(i), y = b.charCodeAt(i);
    if (x !== y) return !(cls(x) && cls(x) === cls(y));
  }
  return false;
}
function keyOrderConflict(value) {
  if (value === null || typeof value !== "object") return null;
  if (Array.isArray(value)) {
    for (const x of value) {
      const c = keyOrderConflict(x);
      if (c) return c;
    }
    return null;
  }
  const keys2 = Object.keys(value);
  for (let i = 0; i < keys2.length; i++) for (let j = i + 1; j < keys2.length; j++) if (ambiguous(keys2[i], keys2[j])) return [keys2[i], keys2[j]];
  for (const k of keys2) {
    const c = keyOrderConflict(value[k]);
    if (c) return c;
  }
  return null;
}
function jcs(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(jcs).join(",") + "]";
  return "{" + Object.keys(value).sort(units).map((k) => JSON.stringify(k) + ":" + jcs(value[k])).join(",") + "}";
}
var IV, PERM, CHUNK_START2, CHUNK_END2, PARENT2, ROOT2, words, cls, units, te;
var init_history_envelope = __esm({
  "src/generated/studio/history-envelope.mjs"() {
    IV = new Uint32Array([1779033703, 3144134277, 1013904242, 2773480762, 1359893119, 2600822924, 528734635, 1541459225]);
    PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    CHUNK_START2 = 1;
    CHUNK_END2 = 2;
    PARENT2 = 4;
    ROOT2 = 8;
    words = (b, o) => {
      const w = new Uint32Array(16);
      for (let i = 0; i < 64 && o + i < b.length; i++) w[i >> 2] |= b[o + i] << 8 * (i & 3);
      return w;
    };
    cls = (u) => u >= 97 && u <= 122 ? 1 : u >= 65 && u <= 90 ? 2 : u >= 48 && u <= 57 ? 3 : 0;
    units = (a, b) => a < b ? -1 : a > b ? 1 : 0;
    te = new TextEncoder();
  }
});

// src/engine/verdantEnvelopeV2.ts
function blake3JcsDigest(value) {
  return `blake3:${blake3(teEnv.encode(jcs(value)))}`;
}
function bytesToHex2(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}
function hexToBytes2(hex3) {
  const clean = hex3.trim().toLowerCase();
  if (!/^[0-9a-f]+$/.test(clean) || clean.length % 2 !== 0) {
    throw new Error("invalid hex");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
function envelopeKeyThumbprint(jwk) {
  if (!jwk?.x || !jwk?.y) return "";
  return `${jwk.x}.${jwk.y}`;
}
function generateReplayNonceHex() {
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  return bytesToHex2(bytes);
}
async function createSignedEnvelopeV2(identity, params) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    throw new Error("refused: SubtleCrypto unavailable for envelope signing");
  }
  const dest = params.destinationKeyId.trim();
  if (!dest) {
    throw new Error("refused: destinationKeyId is required");
  }
  const nonceHex = (params.nonceHex ?? generateReplayNonceHex()).toLowerCase();
  if (!HEX32_RE.test(nonceHex)) {
    throw new Error("refused: nonceHex must be 16 bytes (32 lowercase hex chars)");
  }
  const now = Date.now();
  const issuedAt = new Date(now).toISOString();
  const expiresAt = typeof params.ttlMs === "number" && params.ttlMs > 0 ? new Date(now + params.ttlMs).toISOString() : void 0;
  const unsigned = {
    schema: ENVELOPE_V2_SCHEMA,
    deliveryClass: params.deliveryClass,
    payloadKind: params.payloadKind,
    senderPrismId: identity.prismId,
    destinationKeyId: dest,
    nonceHex,
    ...params.inReplyTo?.trim() ? { inReplyTo: params.inReplyTo.trim() } : {},
    issuedAt,
    ...expiresAt ? { expiresAt } : {},
    payload: params.payload
  };
  const digest = blake3JcsDigest(unsigned);
  const id = `env-${digest.slice(7, 19)}`;
  const privateKey = await subtle2.importKey(
    "jwk",
    identity.privateKeyJwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const sig = new Uint8Array(
    await subtle2.sign(
      { name: "ECDSA", hash: "SHA-256" },
      privateKey,
      new TextEncoder().encode(digest)
    )
  );
  return {
    ...unsigned,
    id,
    digest,
    signatures: {
      p256Hex: bytesToHex2(sig),
      ...params.mlDsa65Hex ? { mlDsa65Hex: params.mlDsa65Hex } : {}
    },
    publicKeyJwk: identity.publicKeyJwk
  };
}
async function verifyEnvelopeV2(raw, ctx = {}) {
  if (!raw || typeof raw !== "object") {
    return { ok: false, code: "ERR_BAD_SCHEMA", reason: "envelope must be an object" };
  }
  const obj = raw;
  if (obj.schema !== ENVELOPE_V2_SCHEMA || typeof obj.id !== "string" || !VALID_DELIVERY_CLASSES.has(String(obj.deliveryClass ?? "")) || !VALID_PAYLOAD_KINDS.has(String(obj.payloadKind ?? "")) || typeof obj.senderPrismId !== "string" || !obj.senderPrismId.startsWith("prism:") || typeof obj.destinationKeyId !== "string" || !obj.destinationKeyId.trim() || typeof obj.nonceHex !== "string" || !HEX32_RE.test(obj.nonceHex) || typeof obj.issuedAt !== "string" || !obj.payload || typeof obj.payload !== "object" || typeof obj.digest !== "string" || !obj.signatures || typeof obj.signatures !== "object" || !obj.publicKeyJwk || typeof obj.publicKeyJwk !== "object") {
    return { ok: false, code: "ERR_BAD_SCHEMA", reason: "missing or invalid envelope v2 fields" };
  }
  const env = raw;
  const now = ctx.nowMs ?? Date.now();
  if (env.expiresAt) {
    const expMs = Date.parse(env.expiresAt);
    if (!Number.isFinite(expMs) || expMs < now) {
      return { ok: false, code: "ERR_EXPIRED", reason: `envelope expired at ${env.expiresAt}` };
    }
  } else if (env.deliveryClass === "ephemeral") {
    const issuedMs = Date.parse(env.issuedAt);
    const maxAge = ctx.maxEphemeralAgeMs ?? 15 * 6e4;
    if (!Number.isFinite(issuedMs) || now - issuedMs > maxAge) {
      return { ok: false, code: "ERR_EXPIRED", reason: "ephemeral envelope exceeded max age" };
    }
  }
  if (ctx.allowedMembers && !ctx.allowedMembers.has(env.senderPrismId)) {
    return {
      ok: false,
      code: "ERR_NON_MEMBER",
      reason: `sender ${env.senderPrismId} is not an authorized member`
    };
  }
  const thumb = envelopeKeyThumbprint(env.publicKeyJwk);
  if (!thumb) {
    return { ok: false, code: "ERR_UNKNOWN_KEY", reason: "envelope missing P-256 public key coordinates" };
  }
  if (ctx.knownKeyThumbprints) {
    const pinned = ctx.knownKeyThumbprints.get(env.senderPrismId);
    if (pinned && pinned !== thumb) {
      return {
        ok: false,
        code: "ERR_UNKNOWN_KEY",
        reason: `public key mismatch for ${env.senderPrismId}`
      };
    }
    if (!pinned && ctx.requireKnownKey) {
      return {
        ok: false,
        code: "ERR_UNKNOWN_KEY",
        reason: `unknown signing key for ${env.senderPrismId}`
      };
    }
  }
  const replayKey = `${env.senderPrismId}:${env.nonceHex}`;
  if (ctx.seenNonces?.has(replayKey)) {
    return { ok: false, code: "ERR_STALE_NONCE", reason: `replayed nonce ${env.nonceHex}` };
  }
  const unsigned = {
    schema: ENVELOPE_V2_SCHEMA,
    deliveryClass: env.deliveryClass,
    payloadKind: env.payloadKind,
    senderPrismId: env.senderPrismId,
    destinationKeyId: env.destinationKeyId,
    nonceHex: env.nonceHex,
    ...env.inReplyTo !== void 0 ? { inReplyTo: env.inReplyTo } : {},
    issuedAt: env.issuedAt,
    ...env.expiresAt !== void 0 ? { expiresAt: env.expiresAt } : {},
    payload: env.payload
  };
  const conflict = keyOrderConflict(unsigned);
  if (conflict) {
    return {
      ok: false,
      code: "ERR_KEY_ORDER",
      reason: `locale-ambiguous JSON key pair (${conflict[0]}, ${conflict[1]}) refused before hashing`
    };
  }
  const expectedDigest = blake3JcsDigest(unsigned);
  const expectedId = `env-${expectedDigest.slice(7, 19)}`;
  if (env.digest !== expectedDigest || env.id !== expectedId) {
    return { ok: false, code: "ERR_DIGEST_MISMATCH", reason: "canonical BLAKE3 digest mismatch" };
  }
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    return { ok: false, code: "ERR_BAD_SIGNATURE", reason: "SubtleCrypto unavailable" };
  }
  try {
    const key = await subtle2.importKey(
      "jwk",
      { kty: "EC", crv: "P-256", x: env.publicKeyJwk.x, y: env.publicKeyJwk.y, ext: true },
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    const sigBytes = hexToBytes2(env.signatures.p256Hex);
    const sigBuf = sigBytes.buffer.slice(sigBytes.byteOffset, sigBytes.byteOffset + sigBytes.byteLength);
    const valid = await subtle2.verify(
      { name: "ECDSA", hash: "SHA-256" },
      key,
      sigBuf,
      new TextEncoder().encode(env.digest)
    );
    if (!valid) {
      return { ok: false, code: "ERR_BAD_SIGNATURE", reason: "ECDSA P-256 signature verification failed" };
    }
  } catch {
    return { ok: false, code: "ERR_BAD_SIGNATURE", reason: "malformed ECDSA P-256 signature" };
  }
  ctx.seenNonces?.add(replayKey);
  return { ok: true, envelope: env, keyThumbprint: thumb };
}
async function createSignedAckEnvelope(identity, original) {
  return createSignedEnvelopeV2(identity, {
    deliveryClass: "ephemeral",
    payloadKind: "ack",
    destinationKeyId: original.senderPrismId,
    inReplyTo: original.id,
    ttlMs: 5 * 6e4,
    payload: {
      ackedId: original.id,
      ackedDigest: original.digest
    }
  });
}
var teEnv, ENVELOPE_V2_SCHEMA, HEX32_RE, VALID_DELIVERY_CLASSES, VALID_PAYLOAD_KINDS;
var init_verdantEnvelopeV2 = __esm({
  "src/engine/verdantEnvelopeV2.ts"() {
    init_history_envelope();
    teEnv = new TextEncoder();
    ENVELOPE_V2_SCHEMA = "verdant/envelope/2";
    HEX32_RE = /^[0-9a-f]{32}$/;
    VALID_DELIVERY_CLASSES = /* @__PURE__ */ new Set(["ephemeral", "persistent"]);
    VALID_PAYLOAD_KINDS = /* @__PURE__ */ new Set([
      "mls-ciphertext",
      "thread-event",
      "jsep-offer",
      "jsep-answer",
      "catalog-pin",
      "ack",
      "reject"
    ]);
  }
});

// src/generated/studio/history-identity.mjs
async function hk(ikm, info) {
  const k = await globalThis.crypto.subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  return new Uint8Array(await globalThis.crypto.subtle.deriveBits({ name: "HKDF", hash: "SHA-256", salt: SALT, info: te2.encode(info) }, k, 256));
}
async function deriveKeys(root) {
  const ikm = unb64u(root.privateKeyJwk.d);
  const j = root.privateKeyJwk;
  const sc = BigInt("0x" + (hexOf(ikm) || "0"));
  if (ikm.length !== 32 || sc <= 0n || sc >= N) throw new Error("the root private key is no P-256 scalar");
  await globalThis.crypto.subtle.importKey("jwk", { kty: "EC", crv: "P-256", d: j.d, x: j.x, y: j.y }, { name: "ECDSA", namedCurve: "P-256" }, false, ["sign"]);
  let vapid;
  for (let i = 0; ; i++) {
    const b = await hk(ikm, "vapid/" + i);
    const d = BigInt("0x" + hexOf(b));
    if (d > 0n && d < N) {
      const k = await globalThis.crypto.subtle.importKey("pkcs8", pk8(P256_PKCS8, b), { name: "ECDSA", namedCurve: "P-256" }, true, ["sign"]);
      vapid = await globalThis.crypto.subtle.exportKey("jwk", k);
      break;
    }
  }
  const x = await globalThis.crypto.subtle.importKey("pkcs8", pk8(PKCS8.X25519, await hk(ikm, "hpke-push-subscription")), { name: "X25519" }, true, ["deriveBits"]);
  const e = await globalThis.crypto.subtle.importKey("pkcs8", pk8(PKCS8.Ed25519, await hk(ikm, "ipns-mailbox")), { name: "Ed25519" }, true, ["sign"]);
  return { vapid, hpke: await globalThis.crypto.subtle.exportKey("jwk", x), ipns: await globalThis.crypto.subtle.exportKey("jwk", e) };
}
var te2, unb64u, N, SALT, hexOf, PKCS8, pk8, P256_PKCS8;
var init_history_identity = __esm({
  "src/generated/studio/history-identity.mjs"() {
    te2 = new TextEncoder();
    unb64u = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
    N = BigInt("0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
    SALT = te2.encode("verdant/agent-key-derivation/1");
    hexOf = (b) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
    PKCS8 = { X25519: "302e020100300506032b656e04220420", Ed25519: "302e020100300506032b657004220420" };
    pk8 = (prefix, d) => Uint8Array.from([...prefix.match(/../g).map((h) => parseInt(h, 16)), ...d]);
    P256_PKCS8 = "3041020100301306072a8648ce3d020106082a8648ce3d030107042730250201010420";
  }
});

// src/generated/studio/push-engine.mjs
var push_engine_exports = {};
__export(push_engine_exports, {
  HPKE_INFO: () => HPKE_INFO,
  LIVENESS: () => LIVENESS,
  MANIFEST_DEPTH: () => MANIFEST_DEPTH,
  MAX_PLAINTEXT: () => MAX_PLAINTEXT,
  RECORD_SIZE: () => RECORD_SIZE,
  TransferRefusal: () => TransferRefusal,
  b64u: () => b64u,
  chachaOpen: () => chachaOpen,
  chachaSeal: () => chachaSeal,
  cidOf: () => cidOf,
  concat: () => concat,
  decryptPush: () => decryptPush,
  encryptPush: () => encryptPush,
  equal: () => equal,
  expand: () => expand,
  extract: () => extract,
  hex: () => hex,
  hmac: () => hmac,
  i2osp: () => i2osp,
  listen: () => listen,
  openOffer: () => openOffer,
  p256Private: () => p256Private,
  receiveFile: () => receiveFile,
  sealOffer: () => sealOffer,
  setupReceiver: () => setupReceiver,
  setupSender: () => setupSender,
  sha256: () => sha256,
  unb64u: () => unb64u2,
  unhex: () => unhex,
  utf8: () => utf8,
  vapidCheck: () => vapidCheck,
  vapidHeader: () => vapidHeader,
  x25519: () => x25519,
  x25519Generate: () => x25519Generate,
  x25519Private: () => x25519Private,
  x25519Public: () => x25519Public,
  x25519PublicOf: () => x25519PublicOf
});
async function gunzip(bytes) {
  try {
    return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  } catch {
    throw new TransferRefusal("ERR_BAD_ENCODING", "the gzip bytes do not decode (RFC 1952)");
  }
}
async function assemble(m, inboxBlock, depth) {
  const parts = [];
  for (const [i, c] of m.chunks.entries()) {
    const b = await inboxBlock(c);
    if (!b) throw new TransferRefusal("ERR_MISSING_CHUNK", "chunk " + i + " of " + m.chunks.length + " at manifest level " + depth + ", " + c + ", is not in the push inbox");
    if (await cidOf(b) !== c) throw new TransferRefusal("ERR_CID_MISMATCH", "chunk " + i + " at manifest level " + depth + " does not hash to " + c);
    parts.push(b);
  }
  const file = concat(...parts);
  const whole = m.fileCid ?? m.cid;
  if (await cidOf(file) !== whole) throw new TransferRefusal("ERR_CID_MISMATCH", "the bytes of manifest level " + depth + " do not hash to its " + (m.fileCid !== void 0 ? "fileCid" : "cid"));
  if (file.length !== m.size || hex(await sha256(file)) !== m.sha256) throw new TransferRefusal("ERR_SHA256_MISMATCH", "the bytes of manifest level " + depth + " do not match its size and sha256");
  if (m.wrapsManifest) {
    if (depth >= MANIFEST_DEPTH) throw new TransferRefusal("ERR_MANIFEST_DEPTH", "a manifest wraps manifests more than " + MANIFEST_DEPTH + " levels deep");
    const inner = isManifest(file);
    if (!inner) throw new TransferRefusal("ERR_BAD_BLOCK", "manifest level " + depth + " wraps bytes that are no verdant/file-manifest/1");
    return assemble(inner, inboxBlock, depth + 1);
  }
  if (m.contentEncoding !== void 0) {
    if (m.contentEncoding !== "gzip") throw new TransferRefusal("ERR_BAD_ENCODING", m.contentEncoding + " is no content encoding of the push inbox, which is gzip");
    const plain = await gunzip(file);
    if (plain.length !== m.uncompressedSize || hex(await sha256(plain)) !== m.uncompressedSha256) throw new TransferRefusal("ERR_SHA256_MISMATCH", "the decoded bytes do not match uncompressedSize and uncompressedSha256");
    return plain;
  }
  return file;
}
async function receiveFile(cid, inboxBlock) {
  const block2 = await inboxBlock(cid);
  if (!block2) throw new TransferRefusal("ERR_MISSING_SOURCE", cid + " names no block of the push inbox");
  if (await cidOf(block2) !== cid) throw new TransferRefusal("ERR_CID_MISMATCH", "the block does not hash to " + cid);
  const m = isManifest(block2);
  return m ? assemble(m, inboxBlock, 1) : block2;
}
var enc, utf8, concat, i2osp, hex, unhex, b64u, unb64u2, equal, subtle, hmac, extract, expand, sha256, rotl, quarter, block, chacha20, le, poly1305, pad16, tag, chachaSeal, chachaOpen, PKCS8_X25519, x25519Private, x25519Public, x25519PublicOf, x25519, x25519Generate, HPKE_INFO, KEM, SUITE, labeledExtract, labeledExpand, sharedSecret, schedule, nonceAt, setupSender, setupReceiver, sealOffer, openOffer, RECORD_SIZE, MAX_PLAINTEXT, p256Public, p256Secret, p256Private, keys, gcm, encryptPush, decryptPush, json64, vapidHeader, vapidCheck, B32, base32, cidOf, LIVENESS, listen, MANIFEST_DEPTH, TransferRefusal, isManifest;
var init_push_engine = __esm({
  "src/generated/studio/push-engine.mjs"() {
    enc = new TextEncoder();
    utf8 = (s) => enc.encode(s);
    concat = (...xs) => {
      const o = new Uint8Array(xs.reduce((n, x) => n + x.length, 0));
      let i = 0;
      for (const x of xs) {
        o.set(x, i);
        i += x.length;
      }
      return o;
    };
    i2osp = (n, w) => {
      const o = new Uint8Array(w);
      for (let i = w - 1; i >= 0; i--) {
        o[i] = n & 255;
        n = Math.floor(n / 256);
      }
      return o;
    };
    hex = (b) => [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
    unhex = (s) => Uint8Array.from(s.match(/../g) || [], (x) => parseInt(x, 16));
    b64u = (b) => {
      let s = "";
      for (const x of b) s += String.fromCharCode(x);
      return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    };
    unb64u2 = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - s.length % 4) % 4)), (c) => c.charCodeAt(0));
    equal = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
    subtle = globalThis.crypto.subtle;
    hmac = async (key, data2) => new Uint8Array(await subtle.sign("HMAC", await subtle.importKey("raw", key.length ? key : new Uint8Array(32), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]), data2));
    extract = (salt, ikm) => hmac(salt.length ? salt : new Uint8Array(32), ikm);
    expand = async (prk, info, length) => {
      let t = new Uint8Array(0), o = new Uint8Array(0);
      for (let i = 1; o.length < length; i++) {
        t = await hmac(prk, concat(t, info, Uint8Array.of(i)));
        o = concat(o, t);
      }
      return o.slice(0, length);
    };
    sha256 = async (data2) => new Uint8Array(await subtle.digest("SHA-256", data2));
    rotl = (v, n) => v << n | v >>> 32 - n;
    quarter = (s, a, b, c, d) => {
      s[a] = s[a] + s[b] >>> 0;
      s[d] = rotl(s[d] ^ s[a], 16) >>> 0;
      s[c] = s[c] + s[d] >>> 0;
      s[b] = rotl(s[b] ^ s[c], 12) >>> 0;
      s[a] = s[a] + s[b] >>> 0;
      s[d] = rotl(s[d] ^ s[a], 8) >>> 0;
      s[c] = s[c] + s[d] >>> 0;
      s[b] = rotl(s[b] ^ s[c], 7) >>> 0;
    };
    block = (key, counter, nonce) => {
      const kv = new DataView(key.buffer, key.byteOffset, 32), nv = new DataView(nonce.buffer, nonce.byteOffset, 12);
      const st = [1634760805, 857760878, 2036477234, 1797285236, ...Array.from({ length: 8 }, (_, i) => kv.getUint32(4 * i, true)), counter >>> 0, ...Array.from({ length: 3 }, (_, i) => nv.getUint32(4 * i, true))];
      const w = st.slice();
      for (let i = 0; i < 10; i++) {
        quarter(w, 0, 4, 8, 12);
        quarter(w, 1, 5, 9, 13);
        quarter(w, 2, 6, 10, 14);
        quarter(w, 3, 7, 11, 15);
        quarter(w, 0, 5, 10, 15);
        quarter(w, 1, 6, 11, 12);
        quarter(w, 2, 7, 8, 13);
        quarter(w, 3, 4, 9, 14);
      }
      const out = new Uint8Array(64), ov = new DataView(out.buffer);
      for (let i = 0; i < 16; i++) ov.setUint32(4 * i, w[i] + st[i] >>> 0, true);
      return out;
    };
    chacha20 = (key, counter, nonce, data2) => {
      const out = new Uint8Array(data2.length);
      for (let j = 0; j < data2.length; j += 64) {
        const k = block(key, counter + j / 64, nonce);
        for (let i = j; i < Math.min(j + 64, data2.length); i++) out[i] = data2[i] ^ k[i - j];
      }
      return out;
    };
    le = (b) => {
      let n = 0n;
      for (let i = b.length - 1; i >= 0; i--) n = n << 8n | BigInt(b[i]);
      return n;
    };
    poly1305 = (key, msg) => {
      const r = le(key.slice(0, 16)) & 0x0ffffffc0ffffffc0ffffffc0fffffffn, s = le(key.slice(16, 32)), p = (1n << 130n) - 5n;
      let acc = 0n;
      for (let i = 0; i < msg.length; i += 16) {
        const c = msg.slice(i, i + 16);
        acc = (acc + le(c) + (1n << BigInt(8 * c.length))) * r % p;
      }
      acc = acc + s & (1n << 128n) - 1n;
      const out = new Uint8Array(16);
      for (let i = 0; i < 16; i++) {
        out[i] = Number(acc & 255n);
        acc >>= 8n;
      }
      return out;
    };
    pad16 = (n) => new Uint8Array((16 - n % 16) % 16);
    tag = (key, nonce, aad, ct) => poly1305(block(key, 0, nonce).slice(0, 32), concat(aad, pad16(aad.length), ct, pad16(ct.length), i2osp(aad.length, 8).reverse(), i2osp(ct.length, 8).reverse()));
    chachaSeal = (key, nonce, aad, pt) => {
      const ct = chacha20(key, 1, nonce, pt);
      return concat(ct, tag(key, nonce, aad, ct));
    };
    chachaOpen = (key, nonce, aad, sealed) => {
      const ct = sealed.slice(0, -16);
      if (!equal(tag(key, nonce, aad, ct), sealed.slice(-16))) throw new Error("ERR_AEAD: the ChaCha20-Poly1305 tag does not verify");
      return chacha20(key, 1, nonce, ct);
    };
    PKCS8_X25519 = unhex("302e020100300506032b656e04220420");
    x25519Private = (d) => subtle.importKey("pkcs8", concat(PKCS8_X25519, d), { name: "X25519" }, true, ["deriveBits"]);
    x25519Public = (x) => subtle.importKey("raw", x, { name: "X25519" }, true, []);
    x25519PublicOf = async (sk) => unb64u2((await subtle.exportKey("jwk", sk)).x);
    x25519 = async (sk, pkRaw) => new Uint8Array(await subtle.deriveBits({ name: "X25519", public: await x25519Public(pkRaw) }, sk, 256));
    x25519Generate = async () => {
      const k = await subtle.generateKey({ name: "X25519" }, true, ["deriveBits"]);
      return { sk: k.privateKey, pk: new Uint8Array(await subtle.exportKey("raw", k.publicKey)) };
    };
    HPKE_INFO = "verdant/push-subscription/1";
    KEM = concat(utf8("KEM"), i2osp(32, 2));
    SUITE = concat(utf8("HPKE"), i2osp(32, 2), i2osp(1, 2), i2osp(3, 2));
    labeledExtract = (id, salt, label, ikm) => extract(salt, concat(utf8("HPKE-v1"), id, utf8(label), ikm));
    labeledExpand = (id, prk, label, info, n) => expand(prk, concat(i2osp(n, 2), utf8("HPKE-v1"), id, utf8(label), info), n);
    sharedSecret = async (dh, kemContext) => labeledExpand(KEM, await labeledExtract(KEM, new Uint8Array(0), "eae_prk", dh), "shared_secret", kemContext, 32);
    schedule = async (ss, info) => {
      const ctx = concat(Uint8Array.of(0), await labeledExtract(SUITE, new Uint8Array(0), "psk_id_hash", new Uint8Array(0)), await labeledExtract(SUITE, new Uint8Array(0), "info_hash", info));
      const secret = await labeledExtract(SUITE, ss, "secret", new Uint8Array(0));
      return { key: await labeledExpand(SUITE, secret, "key", ctx, 32), baseNonce: await labeledExpand(SUITE, secret, "base_nonce", ctx, 12) };
    };
    nonceAt = (base, seq) => {
      const n = base.slice();
      const s = i2osp(seq, 12);
      for (let i = 0; i < 12; i++) n[i] ^= s[i];
      return n;
    };
    setupSender = async (pkR, info, ephemeral) => {
      const e = ephemeral || await x25519Generate();
      const ctx = await schedule(await sharedSecret(await x25519(e.sk, pkR), concat(e.pk, pkR)), info);
      return { enc: e.pk, seal: (seq, aad, pt) => chachaSeal(ctx.key, nonceAt(ctx.baseNonce, seq), aad, pt) };
    };
    setupReceiver = async (skR, enc3, info) => {
      const ctx = await schedule(await sharedSecret(await x25519(skR, enc3), concat(enc3, await x25519PublicOf(skR))), info);
      return { open: (seq, aad, ct) => chachaOpen(ctx.key, nonceAt(ctx.baseNonce, seq), aad, ct) };
    };
    sealOffer = async (pkR, offer) => {
      const s = await setupSender(pkR, utf8(HPKE_INFO));
      return { enc: s.enc, ct: s.seal(0, new Uint8Array(0), offer) };
    };
    openOffer = async (skR, enc3, ct) => (await setupReceiver(skR, enc3, utf8(HPKE_INFO))).open(0, new Uint8Array(0), ct);
    RECORD_SIZE = 4096;
    MAX_PLAINTEXT = 3993;
    p256Public = (raw) => subtle.importKey("raw", raw, { name: "ECDH", namedCurve: "P-256" }, true, []);
    p256Secret = async (sk, pkRaw) => new Uint8Array(await subtle.deriveBits({ name: "ECDH", public: await p256Public(pkRaw) }, sk, 256));
    p256Private = (jwk) => subtle.importKey("jwk", { ...jwk, key_ops: void 0, ext: true }, { name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]);
    keys = async (secret, auth, uaPub, asPub, salt) => {
      const ikm = await expand(await extract(auth, secret), concat(utf8("WebPush: info\0"), uaPub, asPub), 32);
      const prk = await extract(salt, ikm);
      return { cek: await expand(prk, utf8("Content-Encoding: aes128gcm\0"), 16), nonce: await expand(prk, utf8("Content-Encoding: nonce\0"), 12) };
    };
    gcm = async (k, mode, data2) => new Uint8Array(await subtle[mode]({ name: "AES-GCM", iv: k.nonce }, await subtle.importKey("raw", k.cek, "AES-GCM", false, [mode]), data2));
    encryptPush = async (uaPub, auth, plaintext, sender, salt) => {
      if (plaintext.length > MAX_PLAINTEXT) throw new Error("ERR_SPLIT: over 3993 B of plaintext, so the entry goes as CID-addressed chunks");
      const as = sender || await subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]).then(async (k2) => ({ sk: k2.privateKey, pk: new Uint8Array(await subtle.exportKey("raw", k2.publicKey)) }));
      const s = salt || globalThis.crypto.getRandomValues(new Uint8Array(16));
      const k = await keys(await p256Secret(as.sk, uaPub), auth, uaPub, as.pk, s);
      return concat(s, i2osp(RECORD_SIZE, 4), Uint8Array.of(as.pk.length), as.pk, await gcm(k, "encrypt", concat(plaintext, Uint8Array.of(2))));
    };
    decryptPush = async (ua, auth, body) => {
      const salt = body.slice(0, 16), idlen = body[20], asPub = body.slice(21, 21 + idlen);
      const p = await gcm(await keys(await p256Secret(ua.sk, asPub), auth, ua.pk, asPub, salt), "decrypt", body.slice(21 + idlen));
      let i = p.length - 1;
      while (i >= 0 && p[i] === 0) i--;
      if (p[i] !== 2) throw new Error("ERR_BAD_DELIMITER: the plaintext does not end with padding delimiter 2");
      return p.slice(0, i);
    };
    json64 = (o) => b64u(utf8(JSON.stringify(o)));
    vapidHeader = async (sk, pkRaw, endpoint, subject, now) => {
      const t = json64({ typ: "JWT", alg: "ES256" }) + "." + json64({ aud: new URL(endpoint).origin, exp: now + 43200, sub: subject });
      const sig = new Uint8Array(await subtle.sign({ name: "ECDSA", hash: "SHA-256" }, sk, utf8(t)));
      return `vapid t=${t}.${b64u(sig)}, k=${b64u(pkRaw)}`;
    };
    vapidCheck = async (header, endpoint, boundKey, now) => {
      const m = /^vapid t=([^.]+)\.([^.]+)\.([^,]+), k=(.+)$/.exec(header);
      if (!m) throw new Error("ERR_BAD_VAPID: no vapid t= and k= parameters");
      if (m[4] !== boundKey) throw new Error("ERR_VAPID_MISMATCH: the sender key is not the key the channel is restricted to");
      const claims = JSON.parse(new TextDecoder().decode(unb64u2(m[2])));
      if (claims.aud !== new URL(endpoint).origin) throw new Error("ERR_VAPID_AUDIENCE: aud is not the origin of the push resource");
      if (!(claims.exp > now && claims.exp <= now + 86400)) throw new Error("ERR_VAPID_EXPIRY: exp is past or more than 24 hours ahead");
      const pk = await subtle.importKey("raw", unb64u2(m[4]), { name: "ECDSA", namedCurve: "P-256" }, false, ["verify"]);
      if (!await subtle.verify({ name: "ECDSA", hash: "SHA-256" }, pk, unb64u2(m[3]), utf8(m[1] + "." + m[2]))) throw new Error("ERR_BAD_SIGNATURE: the VAPID JWT signature does not verify");
      return claims;
    };
    B32 = "abcdefghijklmnopqrstuvwxyz234567";
    base32 = (b) => {
      let bits = 0, v = 0, o = "";
      for (const x of b) {
        v = v << 8 | x;
        bits += 8;
        while (bits >= 5) {
          o += B32[v >>> bits - 5 & 31];
          bits -= 5;
        }
      }
      if (bits) o += B32[v << 5 - bits & 31];
      return o;
    };
    cidOf = async (bytes) => "b" + base32(concat(Uint8Array.of(1, 85, 18, 32), await sha256(bytes)));
    LIVENESS = { pingMs: 45e3, pongMs: 1e4, silenceMs: 6e4, ageMs: 6e5, jitterMs: 6e4 };
    listen = (opts) => {
      const L = { ...LIVENESS, ...opts.liveness || {} }, state = opts.state, seen = /* @__PURE__ */ new Set();
      let ws = null, timers = [], last = 0, opened = 0, waitingPong = false, stopped = false;
      const clear = () => {
        timers.forEach(clearTimeout);
        timers.forEach(clearInterval);
        timers = [];
      };
      const probe = (why) => {
        clear();
        if (opts.onProbe) opts.onProbe(why);
        try {
          ws && ws.close();
        } catch (e) {
        }
        ws = null;
        if (!stopped) timers.push(setTimeout(open, 0));
      };
      const open = () => {
        ws = opts.connect(opts.url || "wss://push.services.mozilla.com/");
        opened = Date.now();
        last = opened;
        waitingPong = false;
        ws.onopen = () => ws.send(JSON.stringify({ messageType: "hello", use_webpush: true, uaid: state.uaid || "", channelIDs: Object.values(state.channels).map((c) => c.id), broadcasts: {} }));
        ws.onclose = () => {
          if (ws) probe("closed");
        };
        ws.onmessage = async (m) => {
          last = Date.now();
          const text = typeof m.data === "string" ? m.data : new TextDecoder().decode(m.data);
          if (text === "{}") {
            waitingPong = false;
            return;
          }
          const j = JSON.parse(text);
          if (j.messageType === "hello") {
            if (state.uaid && j.uaid !== state.uaid) state.channels = {};
            state.uaid = j.uaid;
            if (opts.onHello) opts.onHello(j);
            return;
          }
          if (j.messageType !== "notification") return;
          ws.send(JSON.stringify({ messageType: "ack", updates: [{ channelID: j.channelID, version: j.version, code: 100 }] }));
          const ch = Object.values(state.channels).find((c) => c.id === j.channelID);
          if (!ch) return;
          const block2 = await decryptPush(ch.ua, ch.auth, unb64u2(j.data));
          const cid = await cidOf(block2);
          const duplicate = seen.has(cid);
          seen.add(cid);
          if (opts.onBlock) await opts.onBlock({ cid, block: block2, duplicate, channel: ch.id });
        };
        const cap = L.ageMs - L.jitterMs + Math.floor(Math.random() * 2 * L.jitterMs);
        timers.push(setInterval(() => {
          const now = Date.now();
          if (waitingPong) return probe("pong-missed");
          if (now - last > L.silenceMs) return probe("silence");
          if (now - opened > cap) return probe("age");
          waitingPong = true;
          ws.send("{}");
          timers.push(setTimeout(() => {
            if (waitingPong) probe("pong-missed");
          }, L.pongMs));
        }, L.pingMs));
      };
      open();
      return { stop: () => {
        stopped = true;
        clear();
        try {
          ws && ws.close();
        } catch (e) {
        }
        ws = null;
      } };
    };
    MANIFEST_DEPTH = 3;
    TransferRefusal = class extends Error {
      constructor(code, why) {
        super("refused " + code + ": " + why);
        this.code = code;
      }
    };
    isManifest = (b) => {
      try {
        const m = JSON.parse(new TextDecoder().decode(b));
        return m && m.schema === "verdant/file-manifest/1" && Array.isArray(m.chunks) ? m : null;
      } catch {
        return null;
      }
    };
  }
});

// src/engine/verdantRootIdentity.ts
var init_verdantRootIdentity = __esm({
  "src/engine/verdantRootIdentity.ts"() {
    init_verdantGatewayRegistry();
    init_history_identity();
    init_history_envelope();
    init_push_engine();
    init_verdantOpenTransport();
  }
});

// src/engine/verdantVerifiedMailboxHead.ts
var MAX_RECORD_BYTES2;
var init_verdantVerifiedMailboxHead = __esm({
  "src/engine/verdantVerifiedMailboxHead.ts"() {
    init_verdantEnvelopeV2();
    init_verdantOpenTransport();
    init_verdantRootIdentity();
    MAX_RECORD_BYTES2 = 10 * 1024;
  }
});

// src/engine/verdantIpnsMailbox.ts
async function sha256HexBytes(bytes) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) throw new Error("refused: WebCrypto SubtleCrypto unavailable");
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const digest = new Uint8Array(await subtle2.digest("SHA-256", buf));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}
async function prepareV2OnlyPartsSigned(bytes, role = "part") {
  const parts = [];
  const signedRecords = [];
  for (let off = 0; off < bytes.byteLength; off += CHUNK_BYTES) {
    const slice = bytes.subarray(off, Math.min(bytes.byteLength, off + CHUNK_BYTES));
    const kp = await createEd25519IpnsKeypair();
    const cid = encodeIdentityCidV1(slice);
    const rec = await createSignedIpnsV2Record({
      privateKeyJwk: kp.privateKeyJwk,
      value: `/ipfs/${cid}`,
      sequence: 1,
      ttlMs: 3e5,
      validityMs: 48 * 36e5,
      v2Only: true
    });
    const partRef = {
      ipns: kp.ipnsName,
      bytes: slice.byteLength,
      sha256: await sha256HexBytes(slice)
    };
    parts.push(partRef);
    signedRecords.push({
      ipnsName: kp.ipnsName,
      recordBytes: rec,
      role,
      partRef
    });
  }
  return { sha256: await sha256HexBytes(bytes), parts, signedRecords };
}
async function fetchPartRecord(route, ipnsName, fetchImpl, via = IPNS_READ_VIA_BROWSER, nowMs = Date.now()) {
  const routingBase = (typeof route === "string" ? route : route.url).replace(/\/+$/, "");
  if (isGatewayRateLimited(routingBase, nowMs)) {
    return null;
  }
  const plain = typeof route !== "string" && route.kind === "trustless-gateway" ? `${routingBase}/ipns/${encodeURIComponent(ipnsName)}?format=ipns-record` : ipnsRecordReadUrl(routingBase, ipnsName, via);
  for (const url of [plain, `${plain}&r=${nowMs.toString(36)}`]) {
    try {
      const res = await fetchImpl(url, {
        headers: { Accept: "application/vnd.ipfs.ipns-record" },
        cache: "no-store"
      });
      if (res.status === 429) {
        markGatewayRateLimited(routingBase, res.headers?.get?.("Retry-After") ?? null, nowMs);
        return null;
      }
      if (!res.ok) continue;
      clearGatewayCooldown(routingBase);
      const dec2 = await verifyAndDecodeIpnsV2Record(ipnsName, new Uint8Array(await res.arrayBuffer()));
      if (dec2.ok && dec2.embeddedBytes) return dec2.embeddedBytes;
    } catch {
    }
  }
  return null;
}
async function readVerifiedParts(routingUrl, ref, fetchImpl, via = IPNS_READ_VIA_BROWSER) {
  const routes = typeof routingUrl === "string" ? [routingUrl] : routingUrl;
  const chunks = [];
  for (const part of ref.parts) {
    let verified = null;
    for (const route of routes) {
      const bytes = await fetchPartRecord(route, part.ipns, fetchImpl, via);
      if (bytes && bytes.byteLength === part.bytes && await sha256HexBytes(bytes) === part.sha256) {
        verified = bytes;
        break;
      }
    }
    if (!verified) return null;
    chunks.push(verified);
  }
  const whole = new Uint8Array(chunks.reduce((n, c) => n + c.byteLength, 0));
  let off = 0;
  for (const c of chunks) {
    whole.set(c, off);
    off += c.byteLength;
  }
  return await sha256HexBytes(whole) === ref.sha256 ? whole : null;
}
async function resolveRelayPayload(envelope, routingUrl, fetchImpl, via = IPNS_READ_VIA_BROWSER) {
  const p = envelope.payload;
  if (p?.relayPayload !== void 0) return p.relayPayload;
  const ref = p?.relayPayloadRef;
  if (!ref || typeof ref.sha256 !== "string" || !Array.isArray(ref.parts) || ref.parts.length === 0) {
    return void 0;
  }
  const bytes = await readVerifiedParts(routingUrl, ref, fetchImpl, via);
  if (!bytes) return void 0;
  try {
    return JSON.parse(td.decode(bytes));
  } catch {
    return void 0;
  }
}
var RELEASE_STEWARD_KEYS, CHUNK_BYTES, te3, td, MAX_INLINE_ENVELOPE_BYTES, MemoryMailboxReservationStore, DEFAULT_BROWSER_MAILBOX_RESERVATION_STORE;
var init_verdantIpnsMailbox = __esm({
  "src/engine/verdantIpnsMailbox.ts"() {
    init_history_walk();
    init_history_envelope();
    init_verdantVerifiedMailboxHead();
    init_verdantEnvelopeV2();
    init_verdantOpenTransport();
    init_verdantGatewayRegistry();
    init_verdantRootIdentity();
    RELEASE_STEWARD_KEYS = Object.freeze([
      {
        role: "verdantui-release-steward",
        publicKeyXY: ["uBtD5UjZQyIbiVXBH0_qRVCDGnXhv6efSEo7okP67_I", "yuIYL0qt0WCuwx7hO7zzKva2WUM-thtxaj8Lmm0WWV4"]
      }
    ]);
    CHUNK_BYTES = 4800;
    te3 = new TextEncoder();
    td = new TextDecoder();
    MAX_INLINE_ENVELOPE_BYTES = 3e3;
    MemoryMailboxReservationStore = class {
      constructor(persistPrefix) {
        this.persistPrefix = persistPrefix;
        this.locks = /* @__PURE__ */ new Map();
        this.reservations = /* @__PURE__ */ new Map();
        this.checkpoints = /* @__PURE__ */ new Map();
        this.highestFences = /* @__PURE__ */ new Map();
        this.activeTurns = /* @__PURE__ */ new Map();
      }
      storageGet(key) {
        if (!this.persistPrefix || typeof window === "undefined" || !window.localStorage) return null;
        try {
          return window.localStorage.getItem(`${this.persistPrefix}:${key}`);
        } catch {
          return null;
        }
      }
      storageSet(key, val) {
        if (!this.persistPrefix || typeof window === "undefined" || !window.localStorage) return;
        try {
          window.localStorage.setItem(`${this.persistPrefix}:${key}`, val);
        } catch {
        }
      }
      storageRemove(key) {
        if (!this.persistPrefix || typeof window === "undefined" || !window.localStorage) return;
        try {
          window.localStorage.removeItem(`${this.persistPrefix}:${key}`);
        } catch {
        }
      }
      nextFenceToken(mailboxId) {
        const rawStored = this.storageGet(`fence:${mailboxId}`);
        const storedFence = rawStored ? Number(rawStored) || 0 : 0;
        const prev = Math.max(this.highestFences.get(mailboxId) ?? 0, storedFence);
        const next = prev + 1;
        this.highestFences.set(mailboxId, next);
        this.storageSet(`fence:${mailboxId}`, String(next));
        return next;
      }
      async runLocked(mailboxId, fn) {
        const prev = this.locks.get(mailboxId) ?? Promise.resolve();
        const runViaLock = async () => fn();
        const run = prev.then(() => {
          const navLocks = globalThis.navigator?.locks;
          if (this.persistPrefix && navLocks && typeof navLocks.request === "function") {
            return navLocks.request(`${this.persistPrefix}:lock:${mailboxId}`, runViaLock);
          }
          return runViaLock();
        });
        const tail = run.then(
          () => void 0,
          () => void 0
        );
        this.locks.set(mailboxId, tail);
        try {
          return await run;
        } finally {
          if (this.locks.get(mailboxId) === tail) {
            this.locks.delete(mailboxId);
          }
        }
      }
      async loadReservation(mailboxId) {
        const mem = this.reservations.get(mailboxId);
        if (mem) return mem;
        const raw = this.storageGet(`res:${mailboxId}`);
        if (!raw) return null;
        try {
          const parsed = JSON.parse(raw);
          if (parsed?.schema === "verdant/mailbox-head-reservation/1") {
            this.reservations.set(mailboxId, parsed);
            return parsed;
          }
        } catch {
        }
        return null;
      }
      async saveReservation(reservation, opts) {
        const existing = await this.loadReservation(reservation.mailboxId);
        if (opts?.expectedFenceToken !== void 0 && existing && existing.fenceToken !== opts.expectedFenceToken) {
          throw new Error(
            `refused ERR_STALE_FENCE_TOKEN: expected fence ${opts.expectedFenceToken}, active fence ${existing.fenceToken}`
          );
        }
        const maxKnownFence = Math.max(
          this.highestFences.get(reservation.mailboxId) ?? 0,
          Number(this.storageGet(`fence:${reservation.mailboxId}`) ?? "0") || 0
        );
        if (opts?.expectedFenceToken !== void 0 && opts.expectedFenceToken < maxKnownFence) {
          throw new Error(
            `refused ERR_STALE_FENCE_TOKEN: fence ${opts.expectedFenceToken} superseded by ${maxKnownFence}`
          );
        }
        this.highestFences.set(reservation.mailboxId, Math.max(maxKnownFence, reservation.fenceToken));
        this.storageSet(`fence:${reservation.mailboxId}`, String(Math.max(maxKnownFence, reservation.fenceToken)));
        const next = { ...reservation, updatedAt: (/* @__PURE__ */ new Date()).toISOString() };
        this.reservations.set(reservation.mailboxId, next);
        this.storageSet(`res:${reservation.mailboxId}`, JSON.stringify(next));
        return next;
      }
      async acquireReservation(params) {
        return this.runLocked(params.mailboxId, async () => {
          const existing = await this.loadReservation(params.mailboxId);
          if (existing) {
            if (existing.eventId !== params.eventId) {
              return { status: "other-reserved", reservation: existing };
            }
            return { status: "resumed", reservation: existing };
          }
          const checkpoint = await this.loadCheckpoint(params.mailboxId);
          const fenceToken = this.nextFenceToken(params.mailboxId);
          const created = {
            schema: "verdant/mailbox-head-reservation/1",
            mailboxId: params.mailboxId,
            reservationId: `rsv-${fenceToken}-${params.eventId.slice(0, 16)}`,
            fenceToken,
            writerId: params.writerId,
            eventId: params.eventId,
            ...params.threadId ? { threadId: params.threadId } : {},
            ...params.originalAudience ? { originalAudience: [...params.originalAudience] } : {},
            ...params.destinationKeyId ? { destinationKeyId: params.destinationKeyId } : {},
            verifiedParentSeq: checkpoint?.sequence ?? 0,
            ...checkpoint?.envelopeId ? { verifiedParentEnvelopeId: checkpoint.envelopeId } : {},
            ...checkpoint?.digest ? { verifiedParentEnvelopeDigest: checkpoint.digest } : {},
            ...checkpoint?.envelopeJson ? { verifiedParentEnvelopeJson: checkpoint.envelopeJson } : {},
            nextSequence: (checkpoint?.sequence ?? 0) + 1,
            state: "reserved",
            outcomeUnknown: false,
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          await this.saveReservation(created);
          return { status: "acquired", reservation: created };
        });
      }
      async fenceReservation(params) {
        return this.runLocked(params.mailboxId, async () => {
          const existing = await this.loadReservation(params.mailboxId);
          if (!existing) {
            throw new Error(`refused ERR_RESERVATION_MISSING: no active reservation for ${params.mailboxId}`);
          }
          if (existing.eventId !== params.eventId) {
            throw new Error(`refused ERR_OTHER_EVENT_RESERVED: mailbox reserved by ${existing.eventId}`);
          }
          if (existing.fenceToken !== params.expectedFenceToken) {
            throw new Error(
              `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.expectedFenceToken}, active fence ${existing.fenceToken}`
            );
          }
          const nextFence = this.nextFenceToken(params.mailboxId);
          const fenced = {
            ...existing,
            fenceToken: nextFence,
            writerId: params.writerId,
            candidateRecordBase64: void 0,
            signedDependencies: void 0,
            prev: void 0,
            envelopeId: void 0,
            envelopeDigest: void 0,
            envelopeJson: void 0,
            outcomeUnknown: false,
            state: "reserved",
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          return this.saveReservation(fenced);
        });
      }
      async commitCheckpointAndRelease(params) {
        return this.runLocked(params.mailboxId, async () => {
          const existing = await this.loadReservation(params.mailboxId);
          if (!existing || existing.reservationId !== params.reservationId) {
            throw new Error(`refused ERR_RESERVATION_MISMATCH: cannot commit released or foreign reservation`);
          }
          if (existing.fenceToken !== params.fenceToken) {
            throw new Error(
              `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.fenceToken}, active fence ${existing.fenceToken}`
            );
          }
          const prevCp = await this.loadCheckpoint(params.mailboxId);
          const nextCp = {
            schema: "verdant/mailbox-checkpoint/1",
            mailboxId: params.mailboxId,
            sequence: Math.max(prevCp?.sequence ?? 0, params.sequence),
            fenceToken: params.fenceToken,
            envelopeId: params.envelopeId,
            digest: params.digest,
            envelopeJson: params.envelopeJson,
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          await this.saveCheckpoint(nextCp);
          this.reservations.delete(params.mailboxId);
          this.storageRemove(`res:${params.mailboxId}`);
          return nextCp;
        });
      }
      async releaseReservation(mailboxId, reservationId, fenceToken) {
        return this.runLocked(mailboxId, async () => {
          const existing = await this.loadReservation(mailboxId);
          if (!existing || existing.reservationId !== reservationId || existing.fenceToken !== fenceToken || existing.state !== "reserved" || existing.candidateRecordBase64 || existing.outcomeUnknown) {
            return;
          }
          this.reservations.delete(mailboxId);
          this.storageRemove(`res:${mailboxId}`);
        });
      }
      async loadCheckpoint(mailboxId) {
        const mem = this.checkpoints.get(mailboxId);
        if (mem) return mem;
        const raw = this.storageGet(`cp:${mailboxId}`);
        if (!raw) return null;
        try {
          const parsed = JSON.parse(raw);
          if (parsed?.schema === "verdant/mailbox-checkpoint/1") {
            this.checkpoints.set(mailboxId, parsed);
            return parsed;
          }
        } catch {
        }
        return null;
      }
      async saveCheckpoint(checkpoint) {
        const prev = await this.loadCheckpoint(checkpoint.mailboxId);
        if (prev && prev.sequence > checkpoint.sequence) return;
        this.checkpoints.set(checkpoint.mailboxId, checkpoint);
        this.storageSet(`cp:${checkpoint.mailboxId}`, JSON.stringify(checkpoint));
      }
      async waitForActiveTurn(mailboxId) {
        const active = this.activeTurns.get(mailboxId);
        if (!active) return false;
        await active.promise;
        return true;
      }
      beginActiveTurn(mailboxId) {
        let resolveFn = () => {
        };
        const promise = new Promise((res) => {
          resolveFn = res;
        });
        const entry = { promise, resolve: resolveFn };
        this.activeTurns.set(mailboxId, entry);
        return () => {
          if (this.activeTurns.get(mailboxId) === entry) {
            this.activeTurns.delete(mailboxId);
          }
          resolveFn();
        };
      }
    };
    DEFAULT_BROWSER_MAILBOX_RESERVATION_STORE = new MemoryMailboxReservationStore("verdant:mbx:v1");
  }
});

// src/engine/verdantEncryptedChat.ts
async function sealChatPayload(params) {
  const entries = Object.entries(params.recipientHpkeKeys).filter(
    ([id, pk]) => id.startsWith("prism:") && typeof pk === "string" && pk.length > 0
  );
  if (entries.length === 0) {
    throw new Error("refused ERR_NO_RECIPIENT_KEYS: at least one recipient HPKE public key is required");
  }
  const defaultPlaintext = params.innerPayloadForRecipient ? null : te4.encode(JSON.stringify(params.innerPayload));
  const recipients = {};
  for (const [prismId, pkB64u] of entries) {
    const pkBytes = unb64u2(pkB64u);
    const recipientPlaintext = params.innerPayloadForRecipient ? te4.encode(JSON.stringify(params.innerPayloadForRecipient(prismId))) : defaultPlaintext;
    const { enc: enc3, ct } = await sealOffer(pkBytes, recipientPlaintext);
    recipients[prismId] = {
      enc: b64u(enc3),
      ct: b64u(ct)
    };
  }
  return {
    type: ENCRYPTED_CHAT_SCHEMA,
    schema: ENCRYPTED_CHAT_SCHEMA,
    suite: HPKE_SUITE_ID,
    threadId: params.threadId,
    senderPrismId: params.senderPrismId,
    at: params.at ?? (/* @__PURE__ */ new Date()).toISOString(),
    recipients
  };
}
async function openChatPayload(params) {
  if (!params.sealed || params.sealed.schema !== ENCRYPTED_CHAT_SCHEMA || !params.sealed.recipients) {
    return null;
  }
  const matchId = params.recipientPrismIds.find(
    (id) => Object.prototype.hasOwnProperty.call(params.sealed.recipients, id)
  );
  if (!matchId) return null;
  const box = params.sealed.recipients[matchId];
  if (!box?.enc || !box?.ct || !params.hpkePrivateJwk?.d) return null;
  const sk = await x25519Private(unb64u2(params.hpkePrivateJwk.d));
  const pt = await openOffer(sk, unb64u2(box.enc), unb64u2(box.ct));
  return JSON.parse(td2.decode(pt));
}
var ENCRYPTED_CHAT_SCHEMA, SUBSTRATE_PROFILE_SCHEMA, HPKE_SUITE_ID, te4, td2;
var init_verdantEncryptedChat = __esm({
  "src/engine/verdantEncryptedChat.ts"() {
    init_push_engine();
    init_verdantRootIdentity();
    ENCRYPTED_CHAT_SCHEMA = "verdant/encrypted-chat/1";
    SUBSTRATE_PROFILE_SCHEMA = "verdant/substrate-profile/1";
    HPKE_SUITE_ID = "DHKEM(X25519,HKDF-SHA256)/HKDF-SHA256/ChaCha20Poly1305";
    te4 = new TextEncoder();
    td2 = new TextDecoder();
  }
});

// src/engine/verdantDurablePushRoutes.ts
var init_verdantDurablePushRoutes = __esm({
  "src/engine/verdantDurablePushRoutes.ts"() {
    init_verdantEncryptedChat();
  }
});

// src/generated/studio/push-flow.mjs
var init_push_flow = __esm({
  "src/generated/studio/push-flow.mjs"() {
  }
});

// src/engine/verdantPushClient.ts
async function sha256HexBytes2(bytes) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) throw new Error("refused ERR_CRYPTO_UNAVAILABLE: SubtleCrypto missing");
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const digest = new Uint8Array(await subtle2.digest("SHA-256", buf));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}
async function createSignedDirectDeliveryReceipt(params) {
  if (!params.recipientIdentity.privateKeyJwk) {
    throw new Error("refused ERR_RECEIPT_KEY_MISSING: recipient privateKeyJwk required");
  }
  const body = {
    schema: DIRECT_DELIVERY_RECEIPT_SCHEMA,
    eventId: params.eventId,
    threadId: params.threadId,
    recipientPrismId: params.recipientIdentity.prismId,
    sealedHash: params.sealedHash,
    issuedAt: params.issuedAt ?? (/* @__PURE__ */ new Date()).toISOString()
  };
  const key = await globalThis.crypto.subtle.importKey(
    "jwk",
    { ...params.recipientIdentity.privateKeyJwk, key_ops: ["sign"], ext: true },
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const sig = new Uint8Array(
    await globalThis.crypto.subtle.sign(
      { name: "ECDSA", hash: "SHA-256" },
      key,
      te5.encode(canonicalJson(body))
    )
  );
  const signatureHex = Array.from(sig, (b) => b.toString(16).padStart(2, "0")).join("");
  return {
    ...body,
    signatureHex,
    publicKeyJwk: params.recipientIdentity.publicKeyJwk
  };
}
async function verifyDirectDeliveryReceipt(receipt2, expected) {
  if (!receipt2 || typeof receipt2 !== "object") {
    return { ok: false, reason: "invalid receipt payload" };
  }
  if (receipt2.schema !== DIRECT_DELIVERY_RECEIPT_SCHEMA) {
    return { ok: false, reason: "schema mismatch" };
  }
  if (!expected.originalAudience.includes(expected.recipientPrismId)) {
    return { ok: false, reason: "recipient outside original audience" };
  }
  if (receipt2.eventId !== expected.eventId) {
    return { ok: false, reason: "eventId mismatch" };
  }
  if (receipt2.threadId !== expected.threadId) {
    return { ok: false, reason: "threadId mismatch" };
  }
  if (receipt2.recipientPrismId !== expected.recipientPrismId) {
    return { ok: false, reason: "recipientPrismId mismatch" };
  }
  if (receipt2.sealedHash !== expected.sealedHash) {
    return { ok: false, reason: "sealedHash mismatch" };
  }
  if (!prismIdMatchesP256KeySync(receipt2.recipientPrismId, receipt2.publicKeyJwk)) {
    return { ok: false, reason: "receipt publicKeyJwk does not match recipientPrismId" };
  }
  if (expected.expectedPublicKeyJwk && (expected.expectedPublicKeyJwk.x !== receipt2.publicKeyJwk.x || expected.expectedPublicKeyJwk.y !== receipt2.publicKeyJwk.y)) {
    return { ok: false, reason: "receipt signing key does not match pinned recipient key" };
  }
  if (typeof receipt2.signatureHex !== "string" || !/^[0-9a-f]+$/i.test(receipt2.signatureHex) || receipt2.signatureHex.length % 2 !== 0) {
    return { ok: false, reason: "malformed receipt signatureHex" };
  }
  const body = {
    schema: receipt2.schema,
    eventId: receipt2.eventId,
    threadId: receipt2.threadId,
    recipientPrismId: receipt2.recipientPrismId,
    sealedHash: receipt2.sealedHash,
    issuedAt: receipt2.issuedAt
  };
  try {
    const verifyKey = await globalThis.crypto.subtle.importKey(
      "jwk",
      { kty: "EC", crv: "P-256", x: receipt2.publicKeyJwk.x, y: receipt2.publicKeyJwk.y, ext: true },
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    const sigBytes = new Uint8Array(
      receipt2.signatureHex.match(/../g).map((h) => parseInt(h, 16))
    );
    const valid = await globalThis.crypto.subtle.verify(
      { name: "ECDSA", hash: "SHA-256" },
      verifyKey,
      sigBytes,
      te5.encode(canonicalJson(body))
    );
    return valid ? { ok: true } : { ok: false, reason: "invalid ECDSA signature" };
  } catch {
    return { ok: false, reason: "receipt signature verification threw" };
  }
}
function directClaimKey(eventId, recipientPrismId) {
  return `${eventId}::${recipientPrismId}`;
}
var DIRECT_DELIVERY_RECEIPT_SCHEMA, DIRECT_PUSH_BLOCK_SCHEMA, DEFAULT_DIRECT_CLAIM_LEASE_MS, DEFAULT_DIRECT_RECEIPT_WAIT_MS, te5, MemoryDirectRecipientClaimStore, DEFAULT_BROWSER_DIRECT_CLAIM_STORE;
var init_verdantPushClient = __esm({
  "src/engine/verdantPushClient.ts"() {
    init_push_engine();
    init_push_flow();
    init_history_identity();
    init_verdantAccessControl();
    init_verdantGatewayRegistry();
    init_studioGeneratorCatalog();
    DIRECT_DELIVERY_RECEIPT_SCHEMA = "verdant/direct-receipt/1";
    DIRECT_PUSH_BLOCK_SCHEMA = "verdant/direct-push-block/1";
    DEFAULT_DIRECT_CLAIM_LEASE_MS = 4e3;
    DEFAULT_DIRECT_RECEIPT_WAIT_MS = 1e4;
    te5 = new TextEncoder();
    MemoryDirectRecipientClaimStore = class {
      constructor(persistPrefix) {
        this.persistPrefix = persistPrefix;
        this.locks = /* @__PURE__ */ new Map();
        this.claims = /* @__PURE__ */ new Map();
      }
      storageGet(key) {
        if (!this.persistPrefix || typeof window === "undefined" || !window.localStorage) return null;
        try {
          return window.localStorage.getItem(`${this.persistPrefix}:${key}`);
        } catch {
          return null;
        }
      }
      storageSet(key, value) {
        if (!this.persistPrefix || typeof window === "undefined" || !window.localStorage) return;
        try {
          window.localStorage.setItem(`${this.persistPrefix}:${key}`, value);
        } catch {
        }
      }
      async runClaimLocked(eventId, recipientPrismId, fn) {
        const key = directClaimKey(eventId, recipientPrismId);
        const prev = this.locks.get(key) ?? Promise.resolve();
        const nextRun = prev.then(fn, fn);
        const tail = nextRun.then(
          () => void 0,
          () => void 0
        );
        this.locks.set(key, tail);
        try {
          return await nextRun;
        } finally {
          if (this.locks.get(key) === tail) {
            this.locks.delete(key);
          }
        }
      }
      async loadClaim(eventId, recipientPrismId) {
        const key = directClaimKey(eventId, recipientPrismId);
        const mem = this.claims.get(key);
        if (mem) return mem;
        const raw = this.storageGet(key);
        if (!raw) return null;
        try {
          const parsed = JSON.parse(raw);
          if (parsed?.schema === "verdant/direct-claim/1") {
            this.claims.set(key, parsed);
            return parsed;
          }
        } catch {
        }
        return null;
      }
      async saveClaim(state) {
        const key = directClaimKey(state.eventId, state.recipientPrismId);
        this.claims.set(key, state);
        this.storageSet(key, JSON.stringify(state));
      }
      async claimRecipient(params) {
        return this.runClaimLocked(params.eventId, params.recipientPrismId, async () => {
          const nowMs = params.nowMs ?? Date.now();
          const leaseMs = params.leaseMs ?? DEFAULT_DIRECT_CLAIM_LEASE_MS;
          const existing = await this.loadClaim(params.eventId, params.recipientPrismId) ?? {
            schema: "verdant/direct-claim/1",
            eventId: params.eventId,
            recipientPrismId: params.recipientPrismId,
            threadId: params.threadId,
            originalAudience: [...params.originalAudience],
            sealedHash: params.sealedHash,
            token: 0,
            owner: null,
            leaseUntilMs: 0,
            transportAckCount: 0,
            waitUntilMs: 0,
            verifiedReceipt: null,
            updatedAt: new Date(nowMs).toISOString()
          };
          const outsideOriginalAudience = !params.originalAudience.includes(params.recipientPrismId);
          const directClaimHeldElsewhere = existing.leaseUntilMs > nowMs && existing.owner !== null && existing.owner !== params.owner;
          const transportAccepted = existing.transportAckCount > 0;
          const receiptWaitActive = transportAccepted && existing.waitUntilMs > nowMs;
          const decision = evaluateGatewayDirectRecipientDecision({
            scopeDenied: params.facts.scopeDenied,
            audienceChanged: params.facts.audienceChanged,
            outsideOriginalAudience,
            verifiedReceipt: Boolean(existing.verifiedReceipt),
            directClaimHeldElsewhere,
            transportAccepted,
            receiptWaitActive,
            routeAuthorized: params.facts.routeAuthorized,
            routeCapable: params.facts.routeCapable,
            routeReachable: params.facts.routeReachable,
            cooldownElapsed: params.facts.cooldownElapsed
          });
          if (decision !== "claimDirectRecipient") {
            return { action: decision, state: existing };
          }
          const nextToken = existing.token + 1;
          const updated = {
            ...existing,
            token: nextToken,
            owner: params.owner,
            leaseUntilMs: nowMs + leaseMs,
            updatedAt: new Date(nowMs).toISOString()
          };
          await this.saveClaim(updated);
          return { action: "claimDirectRecipient", token: nextToken, state: updated };
        });
      }
      async dispatchWithClaim(params) {
        const preCheck = await this.runClaimLocked(params.eventId, params.recipientPrismId, async () => {
          const nowMs = params.nowMs ?? Date.now();
          const row = await this.loadClaim(params.eventId, params.recipientPrismId);
          if (!row) return { stop: true, action: "keepPending", row: null };
          const outsideOriginalAudience = !row.originalAudience.includes(params.recipientPrismId);
          const directClaimHeldElsewhere = row.leaseUntilMs > nowMs && row.owner !== null && row.owner !== params.owner;
          const transportAccepted = row.transportAckCount > 0;
          const receiptWaitActive = transportAccepted && row.waitUntilMs > nowMs;
          const decision = evaluateGatewayDirectRecipientDecision({
            scopeDenied: params.facts.scopeDenied,
            audienceChanged: params.facts.audienceChanged,
            outsideOriginalAudience,
            verifiedReceipt: Boolean(row.verifiedReceipt),
            directClaimHeldElsewhere,
            transportAccepted,
            receiptWaitActive,
            routeAuthorized: params.facts.routeAuthorized,
            routeCapable: params.facts.routeCapable,
            routeReachable: params.facts.routeReachable,
            cooldownElapsed: params.facts.cooldownElapsed
          });
          if (decision !== "claimDirectRecipient") {
            return { stop: true, action: decision, row };
          }
          if (row.owner !== params.owner || row.token !== params.token || row.leaseUntilMs <= nowMs) {
            return { stop: true, action: "fenced", row };
          }
          return { stop: false, row };
        });
        if (preCheck.stop) {
          return { action: preCheck.action, state: preCheck.row };
        }
        const tx = await params.sendFn();
        return this.runClaimLocked(params.eventId, params.recipientPrismId, async () => {
          const nowMs = params.nowMs ?? Date.now();
          const row = await this.loadClaim(params.eventId, params.recipientPrismId);
          if (!row || row.owner !== params.owner || row.token !== params.token) {
            return { action: "fenced", result: tx.result, state: row };
          }
          if (tx.transportAccepted || tx.delivered) {
            const waitMs = params.receiptWaitMs ?? DEFAULT_DIRECT_RECEIPT_WAIT_MS;
            let nextReceipt = row.verifiedReceipt;
            if (tx.receipt) {
              const v = await verifyDirectDeliveryReceipt(tx.receipt, {
                eventId: row.eventId,
                threadId: row.threadId,
                recipientPrismId: row.recipientPrismId,
                originalAudience: row.originalAudience,
                sealedHash: row.sealedHash
              });
              if (v.ok) nextReceipt = tx.receipt;
            }
            const directDeliveredOnly = Boolean(tx.delivered && !tx.transportAccepted);
            const settledNow = Boolean(nextReceipt || directDeliveredOnly);
            const updated = {
              ...row,
              transportAckCount: row.transportAckCount + 1,
              waitUntilMs: settledNow ? 0 : nowMs + waitMs,
              leaseUntilMs: 0,
              owner: null,
              verifiedReceipt: nextReceipt,
              updatedAt: new Date(nowMs).toISOString()
            };
            await this.saveClaim(updated);
            return {
              action: settledNow ? "settled" : "transportAccepted",
              result: tx.result,
              state: updated
            };
          }
          const released = {
            ...row,
            leaseUntilMs: 0,
            owner: null,
            updatedAt: new Date(nowMs).toISOString()
          };
          await this.saveClaim(released);
          return { action: "keepPending", result: tx.result, state: released };
        });
      }
      async settleVerifiedReceipt(params) {
        const verified = await verifyDirectDeliveryReceipt(params.receipt, {
          eventId: params.eventId,
          threadId: params.threadId,
          recipientPrismId: params.recipientPrismId,
          originalAudience: params.originalAudience,
          sealedHash: params.sealedHash,
          expectedPublicKeyJwk: params.expectedPublicKeyJwk
        });
        if (!verified.ok) return "refused";
        return this.runClaimLocked(params.eventId, params.recipientPrismId, async () => {
          const existing = await this.loadClaim(params.eventId, params.recipientPrismId);
          if (existing?.verifiedReceipt) {
            return "duplicate";
          }
          const next = {
            schema: "verdant/direct-claim/1",
            eventId: params.eventId,
            recipientPrismId: params.recipientPrismId,
            threadId: params.threadId,
            originalAudience: [...params.originalAudience],
            sealedHash: params.sealedHash,
            token: existing?.token ?? 0,
            owner: null,
            leaseUntilMs: 0,
            transportAckCount: existing?.transportAckCount ?? 0,
            waitUntilMs: 0,
            verifiedReceipt: params.receipt,
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          await this.saveClaim(next);
          return "recorded";
        });
      }
    };
    DEFAULT_BROWSER_DIRECT_CLAIM_STORE = new MemoryDirectRecipientClaimStore("verdant:direct-claim:v1");
  }
});

// src/engine/verdantBrowserPushInbox.ts
var init_verdantBrowserPushInbox = __esm({
  "src/engine/verdantBrowserPushInbox.ts"() {
    init_verdantPushClient();
  }
});

// src/engine/verdantStewardship.ts
function stewardsOf(grants, context, at) {
  return [...new Set(grants.filter((g2) => g2.context === context && Date.parse(g2.at) <= at && live(g2, at)).map((g2) => g2.subject))];
}
function mayAct(grants, subject, context, action, at) {
  const held = grants.filter((g2) => g2.subject === subject && g2.context === context && live(g2, at) && Date.parse(g2.at) <= at);
  if (held.length === 0) return { ok: false, reason: `ERR_NOT_STEWARD: ${subject} holds no grant for context ${context}` };
  if (!held.some((g2) => g2.actions.includes(action))) return { ok: false, reason: `ERR_ACTION_SCOPE: ${action} is outside ${subject}'s grant for ${context}` };
  return { ok: true };
}
function admitEnrollment(params) {
  const { request, policy } = params;
  const now = Date.parse(params.at);
  const ctx = request.context;
  const quorum = policy.admissionQuorum[ctx];
  if (!Number.isInteger(quorum) || quorum < 1) return { ok: false, reason: `ERR_NO_DECLARED_QUORUM: context ${ctx} has no declared admission quorum` };
  const signers = [...new Set(params.signers)];
  if (signers.includes(request.applicant)) return { ok: false, reason: "ERR_SELF_ADMISSION: an applicant cannot sign their own admission" };
  const current = stewardsOf(params.grants, ctx, now);
  const authorized = current.length > 0 ? signers.filter((s) => mayAct(params.grants, s, ctx, "maintain", now).ok) : signers.filter((s) => (policy.bootstrapSigners[ctx] ?? []).includes(s));
  if (authorized.length < signers.length) {
    return { ok: false, reason: `ERR_SIGNER_SCOPE: a signer is not authorized to admit stewards for ${ctx}` };
  }
  if (authorized.length < quorum) return { ok: false, reason: `ERR_QUORUM: ${authorized.length} of ${quorum} required signers for ${ctx}` };
  return {
    ok: true,
    grant: {
      schema: STEWARD_GRANT_SCHEMA,
      id: params.id,
      subject: request.applicant,
      context: ctx,
      actions: [...new Set(params.actions)],
      grantedBy: authorized,
      enrollment: request.id,
      at: params.at
    }
  };
}
function bootstrapGrant(policy, context, subject, actions, at, id) {
  if (!(policy.bootstrapSigners[context] ?? []).includes(subject)) {
    throw new Error(`ERR_NOT_BOOTSTRAP_SIGNER: ${subject} is not a recorded bootstrap signer for ${context}`);
  }
  if (context === "*" || context.includes("*")) throw new Error("ERR_WILDCARD_CONTEXT");
  return { schema: STEWARD_GRANT_SCHEMA, id, subject, context, actions: [...new Set(actions)], grantedBy: [subject], enrollment: null, at };
}
function isStewardGovernanceEvent(ev) {
  const schema = ev.data?.schema;
  return typeof schema === "string" && GOVERNANCE_EVENT_SCHEMAS.has(schema);
}
function signedByKeys(keys2) {
  return (e) => keys2.some((k) => k.publicKeyXY[0] === e.publicKeyJwk?.x && k.publicKeyXY[1] === e.publicKeyJwk?.y);
}
function foldStewardship(events, isTrustedRoot) {
  const ordered = [...events].sort((a, b) => a.at === b.at ? a.id < b.id ? -1 : 1 : a.at < b.at ? -1 : 1);
  const grants = [];
  const thresholds = {};
  const bootstrapSigners = {};
  const enrollments = /* @__PURE__ */ new Map();
  const pending = /* @__PURE__ */ new Map();
  const refusals = [];
  for (const e of ordered) {
    const d = e.data && typeof e.data === "object" ? e.data : {};
    const at = Date.parse(e.at);
    if (d.schema === STEWARD_BOOTSTRAP_SCHEMA) {
      const contexts = Array.isArray(d.contexts) ? d.contexts.filter((c) => typeof c === "string" && !!c && !c.includes("*")) : [];
      if (!isTrustedRoot(e)) {
        refusals.push(`${e.id}: bootstrap by an untrusted signer`);
        continue;
      }
      for (const ctx of contexts) {
        if (stewardsOf(grants, ctx, at).length > 0) {
          refusals.push(`${e.id}: ${ctx} already has stewards`);
          continue;
        }
        (bootstrapSigners[ctx] ??= []).push(e.senderPrismId);
        grants.push(bootstrapGrant({ bootstrapSigners, admissionQuorum: {} }, ctx, e.senderPrismId, ["maintain", "publish", "curate", "moderate"], e.at, `${e.id}:${ctx}`));
      }
    } else if (d.schema === STEWARD_THRESHOLD_SCHEMA) {
      const ctx = typeof d.context === "string" ? d.context : "";
      const t = Number(d.threshold);
      if (!mayAct(grants, e.senderPrismId, ctx, "maintain", at).ok) {
        refusals.push(`${e.id}: threshold by a non-steward of ${ctx}`);
        continue;
      }
      if (!Number.isInteger(t) || t < 1) {
        refusals.push(`${e.id}: threshold must be a whole number of at least 1`);
        continue;
      }
      thresholds[ctx] = t;
    } else if (d.schema === STEWARD_ENROLLMENT_SCHEMA) {
      if (d.applicant !== e.senderPrismId) {
        refusals.push(`${e.id}: enrollment for someone else`);
        continue;
      }
      enrollments.set(e.id, { schema: STEWARD_ENROLLMENT_SCHEMA, id: e.id, applicant: e.senderPrismId, context: String(d.context ?? ""), work: String(d.work ?? ""), evidence: Array.isArray(d.evidence) ? d.evidence.map(String) : [], at: e.at });
    } else if (d.schema === STEWARD_GRANT_SCHEMA) {
      const req = enrollments.get(String(d.enrollment ?? ""));
      if (!req) {
        refusals.push(`${e.id}: admission names no enrollment`);
        continue;
      }
      if (grants.some((g2) => g2.enrollment === req.id)) continue;
      const actions = (Array.isArray(d.actions) ? d.actions : []).filter((a) => ["maintain", "publish", "curate", "moderate"].includes(String(a))).sort();
      const pend = pending.get(req.id) ?? { signers: [], actions };
      if (pend.actions.join(",") !== actions.join(",")) {
        refusals.push(`${e.id}: admission names different actions`);
        continue;
      }
      if (!mayAct(grants, e.senderPrismId, req.context, "maintain", at).ok) {
        refusals.push(`${e.id}: admission by a non-steward of ${req.context}`);
        continue;
      }
      if (!pend.signers.includes(e.senderPrismId)) pend.signers.push(e.senderPrismId);
      pending.set(req.id, pend);
      const res = admitEnrollment({ request: req, signers: pend.signers, actions, grants, policy: { bootstrapSigners, admissionQuorum: thresholds }, at: e.at, id: e.id });
      if (res.ok) grants.push(res.grant);
      else if (!/ERR_QUORUM/.test(res.reason)) refusals.push(`${e.id}: ${res.reason}`);
    }
  }
  return { grants, thresholds, enrollments: [...enrollments.values()], refusals };
}
var STEWARD_ENROLLMENT_SCHEMA, STEWARD_GRANT_SCHEMA, PART_SEAL_SCHEMA, live, STEWARD_THRESHOLD_SCHEMA, STEWARD_BOOTSTRAP_SCHEMA, GOVERNANCE_EVENT_SCHEMAS;
var init_verdantStewardship = __esm({
  "src/engine/verdantStewardship.ts"() {
    STEWARD_ENROLLMENT_SCHEMA = "verdant-ui/steward-enrollment/1";
    STEWARD_GRANT_SCHEMA = "verdant-ui/steward-grant/1";
    PART_SEAL_SCHEMA = "verdant-ui/part-seal/1";
    live = (g2, at) => !g2.revokedAt || Date.parse(g2.revokedAt) > at;
    STEWARD_THRESHOLD_SCHEMA = "verdant-ui/steward-threshold/1";
    STEWARD_BOOTSTRAP_SCHEMA = "verdant-ui/steward-bootstrap/1";
    GOVERNANCE_EVENT_SCHEMAS = /* @__PURE__ */ new Set([
      STEWARD_BOOTSTRAP_SCHEMA,
      STEWARD_ENROLLMENT_SCHEMA,
      STEWARD_GRANT_SCHEMA,
      STEWARD_THRESHOLD_SCHEMA,
      PART_SEAL_SCHEMA
    ]);
  }
});

// src/engine/contactReturnAckOutbox.ts
var init_contactReturnAckOutbox = __esm({
  "src/engine/contactReturnAckOutbox.ts"() {
  }
});

// src/engine/verdantReleaseDeployer.ts
var init_verdantReleaseDeployer = __esm({
  "src/engine/verdantReleaseDeployer.ts"() {
    init_studioGeneratorCatalog();
    init_verdantLiveUpdater();
  }
});

// src/engine/stitchKernelCustody.ts
function toHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}
function bytesEq(a, b) {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}
async function sha256Bytes(bytes) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    throw new Error("refused: WebCrypto SubtleCrypto unavailable for STCH2 verification");
  }
  if (bytes.buffer instanceof ArrayBuffer) {
    return new Uint8Array(await subtle2.digest("SHA-256", bytes));
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Uint8Array(await subtle2.digest("SHA-256", copy));
}
async function sha256Hex(bytes) {
  return toHex(await sha256Bytes(bytes));
}
function gf256Mul(aIn, bIn) {
  let a = aIn & 255;
  let b = bIn & 255;
  let p = 0;
  for (let i = 0; i < 8; i++) {
    if ((b & 1) !== 0) p ^= a;
    const carry = (a & 128) !== 0;
    a = a << 1 & 255;
    if (carry) a ^= GF256_POLY_LOW;
    b >>= 1;
  }
  return p;
}
function gf256Pow(baseIn, expIn) {
  let base = baseIn & 255;
  let exp = expIn;
  let acc = 1;
  while (exp > 0) {
    if ((exp & 1) !== 0) acc = gf256Mul(acc, base);
    base = gf256Mul(base, base);
    exp >>= 1;
  }
  return acc;
}
function gf256Inv(a) {
  const v = a & 255;
  return v === 0 ? 0 : gf256Pow(v, 254);
}
function cauchyParityCoeff(parityRow, dataCol, k) {
  const x = k + parityRow & 255;
  return gf256Inv(x ^ dataCol & 255);
}
function invertGf256Matrix(matIn) {
  const k = matIn.length;
  const mat = matIn.map((row) => row.slice());
  const inv = Array.from({ length: k }, (_, i) => {
    const row = new Array(k).fill(0);
    row[i] = 1;
    return row;
  });
  for (let col = 0; col < k; col++) {
    let pivot = col;
    while (pivot < k && mat[pivot][col] === 0) pivot++;
    if (pivot === k) {
      throw new Error("refused: singular GF(2^8) Reed-Solomon decoding matrix");
    }
    if (pivot !== col) {
      [mat[col], mat[pivot]] = [mat[pivot], mat[col]];
      [inv[col], inv[pivot]] = [inv[pivot], inv[col]];
    }
    const invDiag = gf256Inv(mat[col][col]);
    for (let j = 0; j < k; j++) {
      mat[col][j] = gf256Mul(mat[col][j], invDiag);
      inv[col][j] = gf256Mul(inv[col][j], invDiag);
    }
    for (let row = 0; row < k; row++) {
      if (row === col) continue;
      const factor = mat[row][col];
      if (factor !== 0) {
        for (let j = 0; j < k; j++) {
          mat[row][j] ^= gf256Mul(factor, mat[col][j]);
          inv[row][j] ^= gf256Mul(factor, inv[col][j]);
        }
      }
    }
  }
  return inv;
}
async function shardStch2KofN(capsuleBytes, k = 4, n = 8) {
  if (!Number.isInteger(k) || !Number.isInteger(n) || k < 1 || k > 32 || n < k || n > 64) {
    throw new Error(`refused: invalid STCH2 geometry k=${k} n=${n}`);
  }
  const originalByteLen = capsuleBytes.byteLength;
  if (originalByteLen < 1 || originalByteLen >= 2 ** 32) {
    throw new Error(`refused: STCH2 capsule length out of range (${originalByteLen})`);
  }
  const manifestRoot = await sha256Bytes(capsuleBytes);
  const manifestRootHex = toHex(manifestRoot);
  const shardPayloadLen = Math.ceil(originalByteLen / k);
  const magicBytes = te6.encode(STCH2_MAGIC);
  const dataPayloads = [];
  for (let i = 0; i < k; i++) {
    const buf = new Uint8Array(shardPayloadLen);
    const start = i * shardPayloadLen;
    if (start < originalByteLen) {
      const end = Math.min(originalByteLen, start + shardPayloadLen);
      buf.set(capsuleBytes.subarray(start, end), 0);
    }
    dataPayloads.push(buf);
  }
  const shards = [];
  for (let index = 0; index < n; index++) {
    let payload;
    if (index < k) {
      payload = dataPayloads[index];
    } else {
      const parityRow = index - k;
      payload = new Uint8Array(shardPayloadLen);
      for (let col = 0; col < k; col++) {
        const coeff = cauchyParityCoeff(parityRow, col, k);
        const src = dataPayloads[col];
        for (let b = 0; b < shardPayloadLen; b++) {
          payload[b] ^= gf256Mul(coeff, src[b]);
        }
      }
    }
    const payloadRoot = await sha256Bytes(payload);
    const rawBytes = new Uint8Array(STCH2_HEADER_BYTES + shardPayloadLen);
    rawBytes.set(magicBytes, 0);
    rawBytes[8] = k;
    rawBytes[9] = n;
    rawBytes[10] = index;
    rawBytes[11] = 0;
    new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength).setUint32(
      12,
      originalByteLen,
      true
    );
    rawBytes.set(manifestRoot, 16);
    rawBytes.set(payloadRoot, 48);
    rawBytes.set(payload, STCH2_HEADER_BYTES);
    shards.push({
      k,
      n,
      index,
      originalByteLen,
      manifestRootHex,
      payloadRootHex: toHex(payloadRoot),
      rawBytes
    });
  }
  return shards;
}
async function verifyStch2Shard(rawBytesInput, expectedManifestRootHex = null) {
  const u8 = rawBytesInput instanceof Uint8Array ? rawBytesInput : new Uint8Array(rawBytesInput);
  if (u8.byteLength <= STCH2_HEADER_BYTES || td3.decode(u8.subarray(0, 8)) !== STCH2_MAGIC) {
    throw new Error("refused: invalid STCH2 shard header");
  }
  const k = u8[8];
  const n = u8[9];
  const index = u8[10];
  const originalByteLen = new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(12, true);
  const manifestRoot = u8.subarray(16, 48);
  const payloadRoot = u8.subarray(48, 80);
  const payload = u8.subarray(STCH2_HEADER_BYTES);
  if (k < 1 || k > 32 || n < k || n > 64 || index >= n) {
    throw new Error(`refused: invalid STCH2 shard geometry k=${k} n=${n} index=${index}`);
  }
  const expectedPayloadLen = Math.ceil(originalByteLen / k);
  if (originalByteLen < 1 || payload.byteLength !== expectedPayloadLen) {
    throw new Error(`refused: STCH2 shard ${index} payload length mismatch`);
  }
  const digest = await sha256Bytes(payload);
  if (!bytesEq(digest, payloadRoot)) {
    throw new Error(`refused: STCH2 shard ${index} payload SHA-256 mismatch`);
  }
  const manifestRootHex = toHex(manifestRoot);
  if (expectedManifestRootHex && manifestRootHex !== expectedManifestRootHex.toLowerCase()) {
    throw new Error(`refused: STCH2 shard ${index} manifestRoot mismatch`);
  }
  return {
    k,
    n,
    index,
    originalByteLen,
    manifestRootHex,
    payloadRootHex: toHex(payloadRoot),
    rawBytes: u8
  };
}
async function recoverStch2KofN(rawShards, expectedManifestRootHex = null) {
  if (rawShards.length === 0) {
    throw new Error("refused: no STCH2 shards supplied for recovery");
  }
  const expected = expectedManifestRootHex ? expectedManifestRootHex.toLowerCase() : null;
  const verified = [];
  const seenIndices = /* @__PURE__ */ new Set();
  const skipped = [];
  let first = null;
  for (const raw of rawShards) {
    let s;
    try {
      s = await verifyStch2Shard(raw, expected ?? first?.manifestRootHex ?? null);
    } catch (err) {
      skipped.push(err instanceof Error ? err.message : String(err));
      continue;
    }
    if (!first) {
      first = s;
    } else if (s.k !== first.k || s.n !== first.n || s.originalByteLen !== first.originalByteLen) {
      skipped.push(`refused: incompatible STCH2 shard ${s.index}`);
      continue;
    }
    if (!seenIndices.has(s.index)) {
      seenIndices.add(s.index);
      verified.push(s);
    }
  }
  if (!first || verified.length < first.k) {
    throw new Error(
      `refused: insufficient STCH2 shards (${verified.length}/${first?.k ?? 1} required)` + (skipped.length ? `; skipped ${skipped.length}: ${skipped[0]}` : "")
    );
  }
  const chosen = verified.slice(0, first.k);
  const k = first.k;
  const payloadLen = chosen[0].rawBytes.byteLength - STCH2_HEADER_BYTES;
  const encMatrix = chosen.map((s) => {
    if (s.index < k) {
      const row = new Array(k).fill(0);
      row[s.index] = 1;
      return row;
    }
    const parityRow = s.index - k;
    return Array.from({ length: k }, (_, col) => cauchyParityCoeff(parityRow, col, k));
  });
  const decMatrix = invertGf256Matrix(encMatrix);
  const recovered = new Uint8Array(k * payloadLen);
  for (let dataIdx = 0; dataIdx < k; dataIdx++) {
    const destOffset = dataIdx * payloadLen;
    const decRow = decMatrix[dataIdx];
    for (let srcIdx = 0; srcIdx < k; srcIdx++) {
      const coeff = decRow[srcIdx];
      if (coeff === 0) continue;
      const srcPayload = chosen[srcIdx].rawBytes.subarray(STCH2_HEADER_BYTES);
      for (let b = 0; b < payloadLen; b++) {
        recovered[destOffset + b] ^= gf256Mul(coeff, srcPayload[b]);
      }
    }
  }
  const capsuleBytes = recovered.subarray(0, first.originalByteLen);
  const actualHex = await sha256Hex(capsuleBytes);
  if (actualHex !== first.manifestRootHex) {
    throw new Error(
      `refused: recovered STCH2 capsule SHA-256 ${actualHex} != manifestRoot ${first.manifestRootHex}`
    );
  }
  return {
    capsuleBytes: new Uint8Array(capsuleBytes),
    manifestRootHex: actualHex,
    k: first.k,
    n: first.n
  };
}
function kernelVerificationPassed(v) {
  return Boolean(
    v && v.verdict === KERNEL_VERDICT_PASSED && Array.isArray(v.checks) && v.checks.length > 0 && v.checks.every((c) => c.verdict === KERNEL_VERDICT_PASSED)
  );
}
function createSelfVerifiedKernelRecord(params) {
  const passed = params.checks.length > 0 && params.checks.every((c) => c.verdict === KERNEL_VERDICT_PASSED);
  return {
    kappa: params.kappa,
    genesisKappa: params.genesisKappa ?? params.kappa,
    parent: params.parent ?? null,
    verification: {
      verifier: params.verifier ?? params.kappa,
      verdict: passed ? KERNEL_VERDICT_PASSED : "failed",
      checks: params.checks
    },
    maintainer: KERNEL_MAINTAINER
  };
}
function createKernelCatalog(initialLineage = []) {
  const chain2 = [...initialLineage];
  return {
    genesis: () => chain2.length > 0 ? chain2[0] : null,
    head: () => chain2.length > 0 ? chain2[chain2.length - 1] : null,
    lineage: () => [...chain2],
    admit(r) {
      const c = r.kappa;
      if (r.signature !== void 0 && r.signature !== null) {
        return {
          ok: false,
          refused: true,
          message: `refused: kernel ${c} carries a key signature, but the kernel is keyless: no key can sign for it, and only the Observer's own verification admits it ${REQ_KERNEL_MAINTAINER}`
        };
      }
      if (r.maintainer !== KERNEL_MAINTAINER) {
        return {
          ok: false,
          refused: true,
          message: `refused: kernel ${c} names the maintainer ${r.maintainer}, but the kernel's only maintainer is the Verdant Observer ${REQ_KERNEL_MAINTAINER}`
        };
      }
      if (!kernelVerificationPassed(r.verification)) {
        return {
          ok: false,
          refused: true,
          message: `refused: the Observer's checks did not pass on kernel ${c}, so it is not admitted`
        };
      }
      const v = r.verification.verifier;
      if (r.parent === null || r.parent === void 0) {
        if (chain2.length > 0) {
          const head2 = chain2[chain2.length - 1];
          return {
            ok: false,
            refused: true,
            message: `refused: kernel ${c} names no parent, but the kernel's genesis is already made and the current kernel is ${head2}`
          };
        }
        if (v !== c || r.genesisKappa !== c) {
          return {
            ok: false,
            refused: true,
            message: `refused: the genesis kernel ${c} was verified by ${v}, not by its own Observer`
          };
        }
        chain2.push(c);
        return {
          ok: true,
          refused: false,
          message: `admitted: kernel ${c} is the kernel's genesis, verified by its own Observer with no key ${REQ_KERNEL_MAINTAINER}`
        };
      }
      const genesis = chain2.length > 0 ? chain2[0] : null;
      if (!chain2.includes(r.parent) || genesis !== r.genesisKappa) {
        return {
          ok: false,
          refused: true,
          message: `refused: the lineage of kernel ${c} does not reach the kernel's genesis (W3C PROV-O wasDerivedFrom)`
        };
      }
      const head = chain2[chain2.length - 1];
      if (r.parent !== head) {
        return {
          ok: false,
          refused: true,
          message: `refused: kernel ${c} derives from ${r.parent}, not from the current kernel ${head}`
        };
      }
      if (v !== head) {
        return {
          ok: false,
          refused: true,
          message: `refused: kernel ${c} was verified by ${v}, not by the Observer of the current kernel ${head}, and no verifier outside the kernel admits a kernel`
        };
      }
      chain2.push(c);
      return {
        ok: true,
        refused: false,
        message: `admitted: kernel ${c} follows ${head}, verified by the Observer of ${head} with no key ${REQ_KERNEL_MAINTAINER}`
      };
    }
  };
}
function parseKernelPin(input) {
  const pin = typeof input === "string" ? JSON.parse(input) : input;
  if (pin?.spec !== KERNEL_PIN_SPEC) {
    throw new Error(`refused: expected ${KERNEL_PIN_SPEC} pin document`);
  }
  const name = String(pin.name ?? "");
  if (!VERDANT_PIN_NAME_RE.test(name)) {
    throw new Error("refused: pin name must be stitch://verdant/<name>");
  }
  const capsuleKappa = String(pin.capsuleKappa ?? "").toLowerCase();
  if (!HEX64_RE.test(capsuleKappa)) {
    throw new Error("refused: pin capsuleKappa must be a 64-char SHA-256 hex digest");
  }
  const dataShardsK = Number(pin.dataShardsK);
  const totalShardsN = Number(pin.totalShardsN);
  const capsuleByteLen = Number(pin.capsuleByteLen);
  if (!Number.isInteger(dataShardsK) || !Number.isInteger(totalShardsN) || dataShardsK < 1 || dataShardsK > 32 || totalShardsN < dataShardsK || totalShardsN > 64) {
    throw new Error(`refused: invalid pin geometry k=${dataShardsK} n=${totalShardsN}`);
  }
  if (!Number.isInteger(capsuleByteLen) || capsuleByteLen < 1 || capsuleByteLen >= 2 ** 32) {
    throw new Error("refused: pin capsuleByteLen must be in [1, 2^32 - 1]");
  }
  const mirrors = Array.isArray(pin.mirrors) ? pin.mirrors.map(String) : void 0;
  const shardFiles = Array.isArray(pin.shardFiles) ? pin.shardFiles.map(String) : void 0;
  const kernel = pin.kernel && typeof pin.kernel === "object" ? pin.kernel : void 0;
  let head;
  if (pin.head !== void 0) {
    if (typeof pin.head !== "string" || !pin.head.startsWith("refs/")) throw new Error("refused: pin head must be a refs/ name");
    head = pin.head;
  }
  let refs;
  if (pin.refs !== void 0) {
    if (!pin.refs || typeof pin.refs !== "object" || Array.isArray(pin.refs)) throw new Error("refused: pin refs must be an object");
    refs = {};
    for (const [ref, oid] of Object.entries(pin.refs)) {
      if (!ref.startsWith("refs/") || typeof oid !== "string" || !/^([0-9a-f]{40}|[0-9a-f]{64})$/.test(oid)) {
        throw new Error(`refused: pin ref ${ref} is malformed`);
      }
      refs[ref] = oid;
    }
  }
  const closure = pin.closure;
  return {
    spec: KERNEL_PIN_SPEC,
    name,
    capsuleKappa,
    capsuleByteLen,
    dataShardsK,
    totalShardsN,
    ...mirrors ? { mirrors } : {},
    ...shardFiles ? { shardFiles } : {},
    ...kernel ? { kernel } : {},
    ...head ? { head } : {},
    ...refs ? { refs } : {},
    ...closure !== void 0 ? { closure } : {}
  };
}
function kernelShardByteLen(pin) {
  return STCH2_HEADER_BYTES + Math.ceil(pin.capsuleByteLen / pin.dataShardsK);
}
async function verifyKernelShard(pin, rawBytes) {
  const s = await verifyStch2Shard(rawBytes, pin.capsuleKappa);
  if (s.k !== pin.dataShardsK || s.n !== pin.totalShardsN || s.originalByteLen !== pin.capsuleByteLen || s.rawBytes.byteLength !== kernelShardByteLen(pin)) {
    throw new Error(`refused: shard ${s.index} geometry or length differs from pin`);
  }
  return s;
}
async function createPrismIdentity(options) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    throw new Error("refused: WebCrypto SubtleCrypto unavailable for Prism identity generation");
  }
  const carrier = options?.carrier ?? "browser";
  const cleanSlug = (options?.slug ?? "").toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "");
  const keyPair = await subtle2.generateKey({ name: "ECDSA", namedCurve: "P-256" }, true, ["sign", "verify"]);
  const publicKeyJwk = await subtle2.exportKey("jwk", keyPair.publicKey);
  const privateKeyJwk = await subtle2.exportKey("jwk", keyPair.privateKey);
  const fp = (await sha256Hex(te6.encode(JSON.stringify({ x: publicKeyJwk.x, y: publicKeyJwk.y })))).slice(0, 8);
  return {
    schema: "verdant/prism-identity/1",
    prismId: cleanSlug ? `prism:${cleanSlug}-${fp}` : `prism:${fp}`,
    serviceInstanceId: `${carrier}-${fp}`,
    carrier,
    publicKeyJwk,
    privateKeyJwk,
    createdAt: (/* @__PURE__ */ new Date()).toISOString()
  };
}
function assertStrictKeys(obj, allowed, label) {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new Error(
        `refused: ${label} forbids unknown or carrier field "${key}" (${CATALOG_PIN_SPEC})`
      );
    }
  }
}
function parseCatalogReference(raw, label) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error(`refused: ${label} must be an object`);
  }
  const rec = raw;
  assertStrictKeys(rec, CATALOG_REF_KEYS, label);
  const name = typeof rec.name === "string" ? rec.name : "";
  if (!CATALOG_NAME_RE.test(name)) {
    throw new Error(`refused: ${label}.name must match stitch://verdant/<seg>(/<seg>)*`);
  }
  const capsuleKappa = typeof rec.capsuleKappa === "string" ? rec.capsuleKappa : "";
  if (!HEX64_RE.test(capsuleKappa) || capsuleKappa !== capsuleKappa.toLowerCase()) {
    throw new Error(`refused: ${label}.capsuleKappa must be 64 lowercase hex characters`);
  }
  const visibility = rec.visibility;
  if (visibility !== CATALOG_VISIBILITY_SHARED && visibility !== CATALOG_VISIBILITY_PRIVATE) {
    throw new Error(`refused: ${label}.visibility must be "shared" or "private"`);
  }
  return { name, capsuleKappa, visibility };
}
function parseCatalogPin(input) {
  const parsed = typeof input === "string" ? JSON.parse(input) : input;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`refused: ${CATALOG_PIN_SPEC} document must be a JSON object`);
  }
  const rec = parsed;
  assertStrictKeys(rec, CATALOG_PIN_KEYS, "catalog pin");
  if (rec.spec !== CATALOG_PIN_SPEC) {
    throw new Error(`refused: expected spec "${CATALOG_PIN_SPEC}"`);
  }
  const name = typeof rec.name === "string" ? rec.name : "";
  if (!CATALOG_NAME_RE.test(name)) {
    throw new Error("refused: catalog pin name must match stitch://verdant/<seg>(/<seg>)*");
  }
  const kernel = parseCatalogReference(rec.kernel, "catalog pin kernel");
  if (!Array.isArray(rec.entries)) {
    throw new Error("refused: catalog pin entries must be an array");
  }
  const entries = rec.entries.map(
    (entry, idx) => parseCatalogReference(entry, `catalog pin entries[${idx}]`)
  );
  return {
    spec: CATALOG_PIN_SPEC,
    name,
    kernel,
    entries
  };
}
async function checkCatalogPin(pin, expectedKernelKappa, holoHost) {
  const kernelMatches = pin.kernel.capsuleKappa === expectedKernelKappa;
  const kernelIsShared = pin.kernel.visibility === CATALOG_VISIBILITY_SHARED;
  const seen = /* @__PURE__ */ new Set();
  let hasDupOrKernelEntry = false;
  for (const entry of pin.entries) {
    if (entry.name === pin.kernel.name || seen.has(entry.name)) {
      hasDupOrKernelEntry = true;
      break;
    }
    seen.add(entry.name);
  }
  if (holoHost && holoHost.isVerified()) {
    const gate = await holoHost.verifyCatalogPin({
      hasUnknownOrCarrier: false,
      kernelMatchesCurrent: kernelMatches,
      kernelIsShared,
      hasDupOrKernelEntry
    });
    if (!gate.ok || gate.refused) {
      throw new Error(gate.raw);
    }
  }
  if (!kernelMatches) {
    throw new Error(
      `refused: catalog pin kernel kappa ${pin.kernel.capsuleKappa} != current kernel ${expectedKernelKappa}`
    );
  }
  if (!kernelIsShared) {
    throw new Error('refused: catalog pin kernel visibility must be "shared"');
  }
  if (hasDupOrKernelEntry) {
    throw new Error("refused: catalog pin contains duplicate entry or repeats kernel name");
  }
  const canonical = {
    spec: CATALOG_PIN_SPEC,
    name: pin.name,
    kernel: {
      name: pin.kernel.name,
      capsuleKappa: pin.kernel.capsuleKappa,
      visibility: pin.kernel.visibility
    },
    entries: pin.entries.map((e) => ({
      name: e.name,
      capsuleKappa: e.capsuleKappa,
      visibility: e.visibility
    }))
  };
  const catalogKappa = await sha256Hex(te6.encode(JSON.stringify(canonical)));
  return { ok: true, catalogKappa };
}
function pinSignaturePreimage(params) {
  return te6.encode(
    [
      PIN_SIGNATURE_SPEC,
      "verdant/pin/1",
      params.name,
      params.capsuleKappa,
      params.headRef,
      params.headCommit,
      params.parentKappa ?? "genesis",
      params.signerPrismId,
      params.signedAt
    ].join("\n")
  );
}
async function signHostedPin(identity, params) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2 || !identity.privateKeyJwk) {
    throw new Error("refused: maintainer private key unavailable to sign VE-88 pin");
  }
  if (!CATALOG_NAME_RE.test(params.name)) {
    throw new Error("refused: VE-88 pin name must match stitch://verdant/<seg>(/<seg>)*");
  }
  const signedAt = (/* @__PURE__ */ new Date()).toISOString();
  const privKey = await subtle2.importKey(
    "jwk",
    identity.privateKeyJwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const preimage = pinSignaturePreimage({
    ...params,
    signerPrismId: identity.prismId,
    signedAt
  });
  const sigBuf = await subtle2.sign({ name: "ECDSA", hash: "SHA-256" }, privKey, new Uint8Array(preimage));
  return {
    spec: PIN_SIGNATURE_SPEC,
    action: "verdant/pin/1",
    name: params.name,
    capsuleKappa: params.capsuleKappa,
    headRef: params.headRef,
    headCommit: params.headCommit,
    parentKappa: params.parentKappa,
    signerPrismId: identity.prismId,
    signedAt,
    publicKeyJwk: identity.publicKeyJwk,
    signatureHex: toHex(new Uint8Array(sigBuf))
  };
}
var te6, td3, KERNEL_PIN_SPEC, KERNEL_CHANNEL_LABEL, KERNEL_CHUNK_BYTES, STCH2_MAGIC, STCH2_HEADER_BYTES, KERNEL_SEND_HIGH_BYTES, KERNEL_SEND_LOW_BYTES, GF256_POLY_LOW, HEX64_RE, VERDANT_PIN_NAME_RE, STITCH_BUDGET_DEFAULTS, KERNEL_MAINTAINER, KERNEL_VERDICT_PASSED, REQ_KERNEL_MAINTAINER, CATALOG_PIN_SPEC, CATALOG_VISIBILITY_SHARED, CATALOG_VISIBILITY_PRIVATE, CATALOG_NAME_RE, CATALOG_REF_KEYS, CATALOG_PIN_KEYS, PIN_SIGNATURE_SPEC;
var init_stitchKernelCustody = __esm({
  "src/engine/stitchKernelCustody.ts"() {
    te6 = new TextEncoder();
    td3 = new TextDecoder();
    KERNEL_PIN_SPEC = "verdant/git-history-pin/2";
    KERNEL_CHANNEL_LABEL = "verdant-kernel-v1";
    KERNEL_CHUNK_BYTES = 16 * 1024;
    STCH2_MAGIC = "STCH2_RS";
    STCH2_HEADER_BYTES = 80;
    KERNEL_SEND_HIGH_BYTES = 1024 * 1024;
    KERNEL_SEND_LOW_BYTES = 256 * 1024;
    GF256_POLY_LOW = 29;
    HEX64_RE = /^[0-9a-f]{64}$/;
    VERDANT_PIN_NAME_RE = /^stitch:\/\/verdant\/[a-z0-9][a-z0-9-]*(\/[a-z0-9][a-z0-9-]*)*$/;
    STITCH_BUDGET_DEFAULTS = Object.freeze({
      requests: 4096,
      transferBytes: 16 * 1024 * 1024,
      storageBytes: 16 * 1024 * 1024,
      computeSteps: 1e6
    });
    KERNEL_MAINTAINER = "observer";
    KERNEL_VERDICT_PASSED = "passed";
    REQ_KERNEL_MAINTAINER = "(REQ-KERNEL-MAINTAINER)";
    CATALOG_PIN_SPEC = "verdant/catalog-pin/1";
    CATALOG_VISIBILITY_SHARED = "shared";
    CATALOG_VISIBILITY_PRIVATE = "private";
    CATALOG_NAME_RE = /^stitch:\/\/verdant\/[a-z0-9-]+(?:\/[a-z0-9-]+)*$/;
    CATALOG_REF_KEYS = /* @__PURE__ */ new Set(["name", "capsuleKappa", "visibility"]);
    CATALOG_PIN_KEYS = /* @__PURE__ */ new Set(["spec", "name", "kernel", "entries"]);
    PIN_SIGNATURE_SPEC = "verdant/pin-signature/1";
  }
});

// src/engine/verdantAgentIdentity.ts
var te7;
var init_verdantAgentIdentity = __esm({
  "src/engine/verdantAgentIdentity.ts"() {
    init_stitchKernelCustody();
    init_studioGeneratorCatalog();
    init_verdantOpenTransport();
    te7 = new TextEncoder();
  }
});

// src/engine/verdantHelperOnboarding.ts
function hexToBytes3(hex3) {
  const clean = hex3.trim();
  if (clean.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(clean)) {
    throw new Error("Invalid hex signature");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
async function verifyDigestP256(publicKeyJwk, digest, signatureHex) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2 || !publicKeyJwk) return false;
  try {
    const key = await subtle2.importKey(
      "jwk",
      publicKeyJwk,
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    const sig = hexToBytes3(signatureHex);
    const sigArr = new Uint8Array(sig.byteLength);
    sigArr.set(sig);
    return await subtle2.verify(
      { name: "ECDSA", hash: "SHA-256" },
      key,
      sigArr,
      te8.encode(digest)
    );
  } catch {
    return false;
  }
}
async function verifyHelperAuthorization(params) {
  const a = params.authz;
  if (!a || a.schema !== HELPER_AUTHORIZATION_SCHEMA) {
    return { ok: false, reason: "ERR_INVALID_AUTHZ_SCHEMA" };
  }
  if (params.revokedPrismIds.has(a.helperPrismId)) {
    return { ok: false, reason: `ERR_HELPER_REVOKED: ${a.helperPrismId} has been revoked` };
  }
  if (params.expectedHelperPrismId && a.helperPrismId !== params.expectedHelperPrismId) {
    return { ok: false, reason: "ERR_AUTHZ_HELPER_MISMATCH" };
  }
  if (params.expectedOwnerKey && (a.ownerPublicKeyJwk?.x !== params.expectedOwnerKey.x || a.ownerPublicKeyJwk?.y !== params.expectedOwnerKey.y)) {
    return { ok: false, reason: "ERR_AUTHZ_UNTRUSTED_OWNER_KEY" };
  }
  const unsigned = {
    schema: a.schema,
    grantId: a.grantId,
    inviteId: a.inviteId,
    ownerPrismId: a.ownerPrismId,
    ownerPublicKeyJwk: a.ownerPublicKeyJwk,
    helperPrismId: a.helperPrismId,
    helperIpnsMailbox: a.helperIpnsMailbox,
    helperPublicKeyJwk: a.helperPublicKeyJwk,
    helperHpkePublicKey: a.helperHpkePublicKey,
    label: a.label,
    scopes: a.scopes,
    issuedAt: a.issuedAt
  };
  const expectedDigest = blake3Digest(canonicalJson(unsigned));
  if (expectedDigest !== a.digest) {
    return { ok: false, reason: "ERR_AUTHZ_DIGEST_MISMATCH" };
  }
  const validSig = await verifyDigestP256(a.ownerPublicKeyJwk, a.digest, a.signatureHex);
  if (!validSig) {
    return { ok: false, reason: "ERR_AUTHZ_SIGNATURE_INVALID" };
  }
  return { ok: true };
}
async function verifyHelperRevocation(params) {
  const r = params.revocation;
  if (!r || r.schema !== HELPER_REVOCATION_SCHEMA || !r.targetPrismId) {
    return { ok: false, reason: "ERR_INVALID_REVOCATION_SCHEMA" };
  }
  if (params.trustedOwnerKeys && params.trustedOwnerKeys.length > 0) {
    const matchesOwner = params.trustedOwnerKeys.some(
      (k) => k.x === r.ownerPublicKeyJwk?.x && k.y === r.ownerPublicKeyJwk?.y
    );
    if (!matchesOwner) {
      return { ok: false, reason: "ERR_REVOCATION_UNTRUSTED_SIGNER" };
    }
  }
  const unsigned = {
    schema: r.schema,
    revocationId: r.revocationId,
    ownerPrismId: r.ownerPrismId,
    ownerPublicKeyJwk: r.ownerPublicKeyJwk,
    targetPrismId: r.targetPrismId,
    ...r.targetIpnsMailbox ? { targetIpnsMailbox: r.targetIpnsMailbox } : {},
    reason: r.reason,
    revokedAt: r.revokedAt
  };
  const expectedDigest = blake3Digest(canonicalJson(unsigned));
  if (expectedDigest !== r.digest) {
    return { ok: false, reason: "ERR_REVOCATION_DIGEST_MISMATCH" };
  }
  const validSig = await verifyDigestP256(r.ownerPublicKeyJwk, r.digest, r.signatureHex);
  if (!validSig) {
    return { ok: false, reason: "ERR_REVOCATION_SIGNATURE_INVALID" };
  }
  return { ok: true };
}
var HELPER_AUTHORIZATION_SCHEMA, HELPER_REVOCATION_SCHEMA, te8;
var init_verdantHelperOnboarding = __esm({
  "src/engine/verdantHelperOnboarding.ts"() {
    init_studioGeneratorCatalog();
    init_verdantOpenTransport();
    HELPER_AUTHORIZATION_SCHEMA = "verdant/helper-authorization/1";
    HELPER_REVOCATION_SCHEMA = "verdant/helper-revocation/1";
    te8 = new TextEncoder();
  }
});

// src/engine/verdantStitchSync.ts
function fromHex(hex3) {
  if (typeof hex3 !== "string" || hex3.length === 0 || hex3.length % 2 !== 0 || !/^[0-9a-f]+$/i.test(hex3)) {
    return null;
  }
  const out = new Uint8Array(hex3.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(hex3.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
function p256KeyThumbprint(jwk) {
  if (!jwk || jwk.kty !== "EC" || jwk.crv !== "P-256") return null;
  if (typeof jwk.x !== "string" || typeof jwk.y !== "string" || !jwk.x || !jwk.y) return null;
  return `${jwk.x}.${jwk.y}`;
}
async function verifyStitchThreadEvent(params) {
  const { event: ev, thread, pinnedKeys, humanHandleAliases } = params;
  if (!ev || ev.schema !== "verdant/thread-event/1") {
    return { ok: false, reason: "refused: unsupported thread event schema" };
  }
  if (!thread) {
    return { ok: false, reason: `refused: unknown thread ${ev.threadId}` };
  }
  const thumb = p256KeyThumbprint(ev.publicKeyJwk);
  if (!thumb) {
    return { ok: false, reason: "refused: missing or non-P-256 publicKeyJwk" };
  }
  const sigBytes = fromHex(ev.signatureHex);
  if (!sigBytes || sigBytes.length < 64) {
    return { ok: false, reason: "refused: missing or malformed ECDSA signatureHex" };
  }
  const isMember = thread.participants.some((p) => {
    if (p.prismId === ev.senderPrismId) return true;
    if (p.kind === "human" && p.githubHandle && p.prismId === `prism:${p.githubHandle}` && humanHandleAliases?.get(p.githubHandle)?.has(ev.senderPrismId)) {
      return true;
    }
    return false;
  });
  if (!isMember) {
    return {
      ok: false,
      reason: `refused: sender ${ev.senderPrismId} is not a member of thread ${thread.id}`
    };
  }
  const pinned = pinnedKeys.get(ev.senderPrismId);
  if (pinned && pinned !== thumb) {
    return {
      ok: false,
      reason: `refused: public key mismatch for ${ev.senderPrismId} (possible impersonation)`
    };
  }
  if (!pinned && /^prism:(?:[a-z0-9-]+-)?([0-9a-f]{8})$/i.test(ev.senderPrismId) && !prismIdMatchesP256KeySync(ev.senderPrismId, ev.publicKeyJwk)) {
    return {
      ok: false,
      reason: `refused ERR_KEY_BINDING: publicKeyJwk does not derive ${ev.senderPrismId}`
    };
  }
  return verifyStitchEventContent(ev, thumb, sigBytes);
}
async function verifyStitchEventContent(ev, thumb, sigBytes) {
  const unsigned = {
    schema: "verdant/thread-event/1",
    threadId: ev.threadId,
    kind: ev.kind,
    at: ev.at,
    senderPrismId: ev.senderPrismId,
    senderKind: ev.senderKind,
    mlsEpoch: ev.mlsEpoch,
    body: ev.body,
    ...ev.data !== void 0 ? { data: ev.data } : {}
  };
  const orderConflict = keyOrderConflict(unsigned);
  if (orderConflict) {
    return {
      ok: false,
      reason: `refused ERR_KEY_ORDER: locale-ambiguous key pair (${orderConflict[0]}, ${orderConflict[1]})`
    };
  }
  const expectedDigest = `blake3:${blake3(te9.encode(jcs(unsigned)))}`;
  if (ev.digest !== expectedDigest) {
    return { ok: false, reason: `refused: BLAKE3 digest mismatch on ${ev.id}` };
  }
  const expectedId = `evt-${expectedDigest.slice(7, 19)}`;
  if (ev.id !== expectedId) {
    return { ok: false, reason: `refused: event id mismatch (${ev.id} != ${expectedId})` };
  }
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) {
    return { ok: false, reason: "refused: WebCrypto SubtleCrypto unavailable for verification" };
  }
  try {
    const verifyKey = await subtle2.importKey(
      "jwk",
      { kty: "EC", crv: "P-256", x: ev.publicKeyJwk.x, y: ev.publicKeyJwk.y, ext: true },
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    const valid = await subtle2.verify(
      { name: "ECDSA", hash: "SHA-256" },
      verifyKey,
      new Uint8Array(sigBytes),
      te9.encode(jcs({ ...unsigned, digest: ev.digest }))
    );
    if (!valid) {
      return { ok: false, reason: `refused: invalid ECDSA P-256 signature on ${ev.id}` };
    }
  } catch (err) {
    return {
      ok: false,
      reason: `refused: signature verification error (${err instanceof Error ? err.message : String(err)})`
    };
  }
  return { ok: true, keyThumbprint: thumb };
}
function threadRecordRefusal(held, incoming, envelopeSender, revokedPrismIds) {
  if (revokedPrismIds && revokedPrismIds.size > 0) {
    if (revokedPrismIds.has(envelopeSender)) {
      return `refused ERR_HELPER_REVOKED: ${envelopeSender} is revoked and cannot update ${incoming.id}`;
    }
    const revokedMember = incoming.participants.find((p) => revokedPrismIds.has(p.prismId));
    if (revokedMember) {
      return `refused ERR_REVOKED_MEMBER_READMISSION: ${revokedMember.prismId} is revoked and cannot be admitted to ${incoming.id}`;
    }
  }
  const authorizedBy = held ?? incoming;
  const senderEntry = authorizedBy.participants.find((p) => p.prismId === envelopeSender);
  if (!senderEntry) {
    return `refused ERR_SPOOFED_THREAD_MEMBERSHIP: ${envelopeSender} is not a participant of ${incoming.id}`;
  }
  if (held) {
    const heldIds = new Set(held.participants.map((p) => p.prismId));
    const incomingIds = new Set(incoming.participants.map((p) => p.prismId));
    const membershipChanged = heldIds.size !== incomingIds.size || [...incomingIds].some((id) => !heldIds.has(id));
    const heldHasHuman = held.participants.some((p) => p.kind === "human");
    if (membershipChanged && heldHasHuman && senderEntry.kind === "agent") {
      return `refused ERR_UNAUTHORIZED_ROSTER_MUTATION: agent ${envelopeSender} cannot mutate membership of human-owned thread ${incoming.id}`;
    }
  }
  return null;
}
var te9;
var init_verdantStitchSync = __esm({
  "src/engine/verdantStitchSync.ts"() {
    init_verdantDurablePushRoutes();
    init_history_envelope();
    init_verdantPushClient();
    init_verdantBrowserPushInbox();
    init_verdantPushClient();
    init_verdantStewardship();
    init_studioGeneratorCatalog();
    init_verdantEnvelopeV2();
    init_verdantIpnsMailbox();
    init_verdantGatewayRegistry();
    init_contactReturnAckOutbox();
    init_verdantAccessControl();
    init_verdantReleaseDeployer();
    init_verdantRootIdentity();
    init_verdantEncryptedChat();
    init_verdantAgentIdentity();
    init_verdantHelperOnboarding();
    init_verdantPairedChatPush();
    te9 = new TextEncoder();
  }
});

// src/engine/verdantPairedChatPush.ts
function pushTopic(route) {
  const topic = route.grant.grantId + "." + route.threadId;
  const guests = route.guestPrismIds ?? [];
  return guests.length ? topic + ".group." + [...guests].sort().join(",") : topic;
}
function pairedThread(thread, route) {
  if (!thread || thread.id !== route.threadId) return false;
  const guests = route.guestPrismIds ?? [];
  const expected = [route.grant.ownerPrismId, route.grant.helperPrismId, ...guests];
  const members = new Map(thread.participants.map((p) => [p.prismId, p.kind]));
  return new Set(expected).size === expected.length && members.size === thread.participants.length && members.size === expected.length && expected.every((id) => members.has(id)) && guests.every((id) => members.get(id) === "human");
}
function hasGroupRecipients(route, recipients) {
  const expected = [route.grant.ownerPrismId, route.grant.helperPrismId, ...route.guestPrismIds ?? []];
  return Boolean(recipients && Object.keys(recipients).length === expected.length && expected.every((id) => Object.hasOwn(recipients, id)));
}
async function sendAlongsidePairedChat(durable, paired) {
  let resolveStored;
  const stored = new Promise((resolve5) => {
    resolveStored = resolve5;
  });
  let attempt;
  const normal = durable((sealed) => {
    attempt = paired(sealed);
    void attempt.then(resolveStored, () => {
    });
  }).then((result) => {
    if (!attempt) return result;
    return attempt.catch(() => result);
  });
  return Promise.race([normal, stored]);
}
function localPushUrl(port) {
  if (typeof port !== "string" || !/^\d{1,5}$/.test(port) || Number(port) < 1024 || Number(port) > 65535)
    throw new Error("Invalid local helper port");
  return "http://127.0.0.1:" + Number(port);
}
async function postPairedChat(route, identity, sealedChat, eventId) {
  if (sealedChat.threadId !== route.threadId || sealedChat.senderPrismId !== identity.prismId)
    throw new Error("Sealed chat does not match the paired route");
  const receiver = identity.prismId === route.grant.ownerPrismId ? route.grant.helperPrismId : route.grant.ownerPrismId;
  if (!sealedChat.recipients?.[receiver] || !hasGroupRecipients(route, sealedChat.recipients))
    throw new Error("Missing sealed payload for the paired recipient");
  const envelope = await createSignedEnvelopeV2(identity, {
    destinationKeyId: pushTopic(route),
    deliveryClass: "persistent",
    payloadKind: "mls-ciphertext",
    payload: { eventId, relayPayload: { type: ENCRYPTED_CHAT_SCHEMA, sealedChat } }
  });
  const res = await fetch(route.url + "/mailbox/envelope", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(envelope),
    credentials: "omit",
    redirect: "error",
    signal: AbortSignal.timeout(4e3)
  });
  if (!res.ok) throw new Error("Paired chat publish failed (" + res.status + ")");
  const { ack } = await res.json();
  const helper = route.grant.helperPrismId;
  const pin = p256KeyThumbprint(route.grant.helperPublicKeyJwk);
  if (!pin) throw new Error("Missing helper key");
  const checked = await verifyEnvelopeV2(ack, {
    allowedMembers: /* @__PURE__ */ new Set([helper]),
    knownKeyThumbprints: /* @__PURE__ */ new Map([[helper, pin]]),
    requireKnownKey: true
  });
  if (!checked.ok || checked.envelope.payloadKind !== "ack" || checked.envelope.inReplyTo !== envelope.id)
    throw new Error("Missing signed acknowledgement from the paired helper");
}
async function openPairedEvent(raw, route, peer, thread, open) {
  if (!pairedThread(thread, route)) throw new Error("Paired thread membership changed");
  const g2 = route.grant;
  const key = peer === g2.ownerPrismId ? g2.ownerPublicKeyJwk : peer === g2.helperPrismId ? g2.helperPublicKeyJwk : null;
  const pin = p256KeyThumbprint(key);
  if (!pin) throw new Error("Unknown chat peer");
  const pins = /* @__PURE__ */ new Map([[peer, pin]]);
  const checked = await verifyEnvelopeV2(raw, {
    allowedMembers: /* @__PURE__ */ new Set([peer]),
    knownKeyThumbprints: pins,
    requireKnownKey: true
  });
  if (!checked.ok) throw new Error(checked.reason);
  const env = checked.envelope;
  const wire = env.payload.relayPayload;
  const sealed = wire?.sealedChat;
  if (env.destinationKeyId !== pushTopic(route) || env.payloadKind !== "mls-ciphertext" || wire?.type !== ENCRYPTED_CHAT_SCHEMA || sealed?.schema !== ENCRYPTED_CHAT_SCHEMA || sealed.threadId !== route.threadId || sealed.senderPrismId !== peer || !hasGroupRecipients(route, sealed.recipients))
    throw new Error("Unexpected chat envelope");
  const inner = await open(sealed);
  const ev = inner?.event;
  if (inner?.type !== "verdant/thread-event/1" || !ev || ev.kind !== "message" || ev.id !== env.payload.eventId || ev.threadId !== route.threadId || ev.senderPrismId !== peer || ev.mlsEpoch !== thread.mlsEpoch)
    throw new Error("Unexpected inner chat event");
  const verdict = await verifyStitchThreadEvent({ event: ev, thread, pinnedKeys: pins });
  if (!verdict.ok) throw new Error(verdict.reason);
  return ev;
}
var init_verdantPairedChatPush = __esm({
  "src/engine/verdantPairedChatPush.ts"() {
    init_verdantEnvelopeV2();
    init_verdantEncryptedChat();
    init_verdantStitchSync();
  }
});

// scripts/verdant-paired-push-peer.ts
var verdant_paired_push_peer_exports = {};
__export(verdant_paired_push_peer_exports, {
  startPairedPushPeer: () => startPairedPushPeer
});
import { createServer as createServer4 } from "node:http";
import { mkdirSync as mkdirSync5, chmodSync } from "node:fs";
import { join as join5 } from "node:path";
import { DatabaseSync } from "node:sqlite";
async function startPairedPushPeer(options) {
  const { route, identity } = options;
  const g2 = route.grant;
  const topic = pushTopic(route);
  const pins = /* @__PURE__ */ new Map([
    [g2.ownerPrismId, p256KeyThumbprint(g2.ownerPublicKeyJwk)],
    [g2.helperPrismId, p256KeyThumbprint(g2.helperPublicKeyJwk)]
  ]);
  const port = Number(new URL(route.url).port);
  mkdirSync5(options.directory, { recursive: true, mode: 448 });
  const path = join5(options.directory, "paired-chat-push.sqlite");
  const db = new DatabaseSync(path);
  chmodSync(path, 384);
  db.exec(
    "PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS frames(seq INTEGER PRIMARY KEY, topic TEXT NOT NULL, id TEXT UNIQUE NOT NULL, envelope TEXT NOT NULL); CREATE INDEX IF NOT EXISTS frames_topic ON frames(topic,seq); CREATE TABLE IF NOT EXISTS proofs(id TEXT PRIMARY KEY, expires INTEGER NOT NULL)"
  );
  const store = db.prepare("INSERT OR IGNORE INTO frames(topic,id,envelope) VALUES(?,?,?)");
  db.exec(
    "CREATE TABLE IF NOT EXISTS displayed(topic TEXT NOT NULL, id TEXT PRIMARY KEY, event_id TEXT NOT NULL, at TEXT NOT NULL)"
  );
  const after = db.prepare(
    "SELECT seq,envelope FROM frames WHERE topic=? AND seq>? ORDER BY seq LIMIT 16"
  );
  const streams = /* @__PURE__ */ new Map();
  const server = createServer4(async (req, res) => {
    const origin = req.headers.origin;
    if (req.headers.host !== "127.0.0.1:" + port || origin && origin !== options.browserOrigin) {
      res.writeHead(403).end();
      return;
    }
    if (origin) res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
    res.setHeader("Cache-Control", "no-store");
    const streamPath = "/mailbox/" + encodeURIComponent(topic) + "/stream";
    if (req.url !== "/mailbox/envelope" && req.url !== "/mailbox/receipt" && req.url !== streamPath) {
      res.writeHead(404).end();
      return;
    }
    if (req.method === "OPTIONS") {
      res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type, Accept");
      if (origin) res.setHeader("Access-Control-Allow-Private-Network", "true");
      res.writeHead(204).end();
      return;
    }
    if (req.method !== "POST" || !options.active()) {
      res.writeHead(403).end();
      return;
    }
    try {
      const chunks = [];
      let size = 0;
      for await (const piece of req) {
        size += piece.length;
        if (size > 2 * 1024 * 1024) {
          res.writeHead(413).end();
          return;
        }
        chunks.push(piece);
      }
      const raw = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      const checked = await verifyEnvelopeV2(raw, {
        allowedMembers: new Set(pins.keys()),
        knownKeyThumbprints: pins,
        requireKnownKey: true
      });
      if (!checked.ok || checked.envelope.destinationKeyId !== topic || !options.active()) {
        res.writeHead(403).end();
        return;
      }
      const env = checked.envelope;
      if (req.url === "/mailbox/receipt") {
        const eventId = env.payload.eventId;
        if (env.senderPrismId !== g2.ownerPrismId || env.payloadKind !== "ack" || env.deliveryClass !== "ephemeral" || env.payload.op !== "displayed" || !env.inReplyTo || typeof eventId !== "string" || !db.prepare(
          "SELECT 1 FROM frames WHERE topic=? AND id=? AND json_extract(envelope,'$.payload.eventId')=?"
        ).get(topic, env.inReplyTo, eventId)) {
          res.writeHead(403).end();
          return;
        }
        const at = (/* @__PURE__ */ new Date()).toISOString();
        if (db.prepare("INSERT OR IGNORE INTO displayed VALUES(?,?,?,?)").run(topic, env.inReplyTo, eventId, at).changes)
          options.displayed(eventId, at);
        res.writeHead(204).end();
        return;
      }
      if (req.url === streamPath) {
        const since = env.payload.since;
        const expiry = Date.parse(env.expiresAt ?? "");
        if (env.senderPrismId !== g2.ownerPrismId || env.deliveryClass !== "ephemeral" || env.payloadKind !== "ack" || env.inReplyTo !== g2.grantId || env.payload.op !== "open-chat-stream" || !Number.isSafeInteger(since) || since < 0 || !(expiry > Date.now() && expiry <= Date.now() + 6e4)) {
          res.writeHead(403).end();
          return;
        }
        db.prepare("DELETE FROM proofs WHERE expires<=?").run(Date.now());
        if (!db.prepare("INSERT OR IGNORE INTO proofs VALUES (?,?)").run(env.id, expiry).changes) {
          res.writeHead(409).end();
          return;
        }
        res.writeHead(200, { "Content-Type": "text/event-stream", "X-Accel-Buffering": "no" });
        res.write(": ready\n\n");
        let cursor = since, waiting = false;
        const pump = () => {
          if (waiting || res.destroyed) return;
          if (!options.active()) {
            res.end();
            return;
          }
          for (; ; ) {
            const rows = after.all(topic, cursor);
            if (!rows.length) return;
            for (const row of rows) {
              cursor = Number(row.seq);
              const canWrite = res.write("id: " + cursor + "\ndata: " + row.envelope + "\n\n");
              if (!canWrite) {
                waiting = true;
                res.once("drain", () => {
                  waiting = false;
                  pump();
                });
                return;
              }
            }
          }
        };
        streams.set(res, pump);
        res.on("close", () => streams.delete(res));
        pump();
        return;
      }
      const receiver = env.senderPrismId === g2.ownerPrismId ? g2.helperPrismId : g2.ownerPrismId;
      const wire = env.payload.relayPayload;
      if (env.payloadKind !== "mls-ciphertext" || env.deliveryClass !== "persistent" || typeof env.payload.eventId !== "string" || wire?.type !== "verdant/encrypted-chat/1" || wire.sealedChat?.schema !== wire.type || wire.sealedChat.threadId !== route.threadId || wire.sealedChat.senderPrismId !== env.senderPrismId || !wire.sealedChat.recipients?.[receiver] || !hasGroupRecipients(route, wire.sealedChat.recipients)) {
        res.writeHead(400).end();
        return;
      }
      if (env.senderPrismId === g2.ownerPrismId) {
        await options.acceptOwner(env);
      } else {
        store.run(topic, env.id, JSON.stringify(env));
        for (const pump of streams.values()) pump();
      }
      const ack = await createSignedAckEnvelope(identity, env);
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ ack }));
    } catch {
      if (!res.headersSent) res.writeHead(400);
      res.end();
    }
  });
  try {
    await new Promise((ok, fail2) => {
      server.once("error", fail2);
      server.listen(port, "127.0.0.1", ok);
    });
  } catch (err) {
    db.close();
    throw err;
  }
  return {
    async close() {
      for (const res of streams.keys()) res.end();
      await new Promise((ok, fail2) => server.close((err) => err ? fail2(err) : ok()));
      db.close();
    }
  };
}
var init_verdant_paired_push_peer = __esm({
  "scripts/verdant-paired-push-peer.ts"() {
    init_verdantEnvelopeV2();
    init_verdantStitchSync();
    init_verdantPairedChatPush();
  }
});

// scripts/verdant-mcp-server.ts
init_verdantGatewayRegistry();
init_verdantOpenTransport();
init_verdantAccessControl();
init_verdantIpnsMailbox();
import { execFileSync as execFileSync2 } from "node:child_process";
import {
  appendFileSync as appendFileSync2,
  closeSync,
  existsSync as existsSync4,
  mkdirSync as mkdirSync6,
  openSync,
  readdirSync as readdirSync3,
  readFileSync as readFileSync4,
  rmSync as rmSync2,
  statSync as statSync2,
  unlinkSync as unlinkSync2,
  writeFileSync as writeFileSync4
} from "node:fs";
import { join as join6, resolve as resolve4 } from "node:path";

// src/engine/observerStreamBus.ts
var MAX_EVENTS = 512;
var MAX_SPANS = 256;
var fallbackCounter = 1;
function randomHex(byteCount) {
  const bytes = new Uint8Array(byteCount);
  if (typeof globalThis.crypto !== "undefined" && typeof globalThis.crypto.getRandomValues === "function") {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    let seed = (Date.now() ^ fallbackCounter++ * 2654435761) >>> 0;
    for (let i = 0; i < byteCount; i++) {
      seed = Math.imul(seed, 1664525) + 1013904223 >>> 0;
      bytes[i] = seed >>> 24 & 255;
    }
  }
  let hex3 = "";
  let allZero = true;
  for (let i = 0; i < bytes.length; i++) {
    if (bytes[i] !== 0) allZero = false;
    hex3 += bytes[i].toString(16).padStart(2, "0");
  }
  if (allZero) {
    return `${hex3.slice(0, -1)}1`;
  }
  return hex3;
}
function createTraceId() {
  return randomHex(16);
}
function createSpanId() {
  return randomHex(8);
}
function createTraceContext(parent) {
  return {
    traceId: parent?.traceId ?? createTraceId(),
    spanId: createSpanId(),
    parentSpanId: parent?.spanId,
    traceFlags: parent?.traceFlags ?? 1
  };
}
function sanitizeAttributes(attrs) {
  const out = {};
  if (!attrs) return out;
  for (const [k, v] of Object.entries(attrs)) {
    if (v === void 0 || v === null) continue;
    if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
      out[k] = v;
    }
  }
  return out;
}
function toOtlpAttributes(attrs) {
  const out = [];
  for (const [key, val] of Object.entries(attrs)) {
    if (val === void 0 || val === null) continue;
    if (typeof val === "string") {
      out.push({ key, value: { stringValue: val } });
    } else if (typeof val === "boolean") {
      out.push({ key, value: { boolValue: val } });
    } else if (typeof val === "number" && Number.isFinite(val)) {
      out.push({
        key,
        value: Number.isInteger(val) ? { intValue: String(val) } : { doubleValue: val }
      });
    }
  }
  return out;
}
function msToUnixNano(ms) {
  return `${Math.max(0, Math.round(ms))}000000`;
}
function spanKindCode(kind) {
  switch (kind) {
    case "INTERNAL":
      return 1;
    case "SERVER":
      return 2;
    case "CLIENT":
      return 3;
    case "PRODUCER":
      return 4;
    case "CONSUMER":
      return 5;
  }
}
var ObserverStreamBus = class {
  constructor() {
    this.events = [];
    this.spans = [];
    this.listeners = /* @__PURE__ */ new Set();
    this.spanListeners = /* @__PURE__ */ new Set();
    this.endpoints = /* @__PURE__ */ new Map();
    this.eventSeq = 1;
  }
  setActiveTraceContext(ctx) {
    this.activeTraceContext = ctx;
  }
  getActiveTraceContext() {
    return this.activeTraceContext;
  }
  async runWithTraceContext(ctx, fn) {
    const prev = this.activeTraceContext;
    this.activeTraceContext = ctx;
    try {
      return await fn();
    } finally {
      this.activeTraceContext = prev;
    }
  }
  emit(input) {
    const ctx = input.traceContext ?? createTraceContext();
    const event = {
      id: `evt_${this.eventSeq++}`,
      name: input.name,
      timestampMs: Date.now(),
      traceId: ctx.traceId,
      spanId: ctx.spanId,
      endpointKind: input.endpointKind,
      endpointId: input.endpointId,
      status: input.status ?? "ok",
      attributes: sanitizeAttributes(input.attributes),
      body: input.body
    };
    this.events.push(event);
    if (this.events.length > MAX_EVENTS) {
      this.events.shift();
    }
    for (const sub of this.listeners) {
      if (sub.filter) {
        if (sub.filter.endpointKind && sub.filter.endpointKind !== event.endpointKind) continue;
        if (sub.filter.endpointId && sub.filter.endpointId !== event.endpointId) continue;
        if (sub.filter.namePrefix && !event.name.startsWith(sub.filter.namePrefix)) continue;
      }
      try {
        sub.fn(event);
      } catch {
      }
    }
    return event;
  }
  startSpan(name, opts) {
    const context = createTraceContext(opts.parentContext);
    const startTimeMs = Date.now();
    const mutableAttrs = sanitizeAttributes(opts.attributes);
    const spanEvents = [];
    let ended = false;
    const recordSpan = (span) => {
      const idx = this.spans.findIndex((s) => s.spanId === span.spanId);
      if (idx >= 0) {
        this.spans[idx] = span;
      } else {
        this.spans.push(span);
        if (this.spans.length > MAX_SPANS) {
          this.spans.shift();
        }
      }
      for (const listener of this.spanListeners) {
        try {
          listener(span);
        } catch {
        }
      }
    };
    const initialSpan = {
      traceId: context.traceId,
      spanId: context.spanId,
      parentSpanId: context.parentSpanId,
      name,
      kind: opts.kind ?? "INTERNAL",
      endpointKind: opts.endpointKind,
      endpointId: opts.endpointId,
      startTimeMs,
      status: "unset",
      attributes: { ...mutableAttrs },
      events: []
    };
    recordSpan(initialSpan);
    return {
      context,
      addEvent: (eventName, attributes, body, status = "ok") => {
        const ev = this.emit({
          name: eventName,
          endpointKind: opts.endpointKind,
          endpointId: opts.endpointId,
          traceContext: context,
          status,
          attributes,
          body
        });
        spanEvents.push(ev);
        return ev;
      },
      setAttributes: (attrs) => {
        Object.assign(mutableAttrs, sanitizeAttributes(attrs));
      },
      end: (status = "ok", errorMessage) => {
        const endTimeMs = Math.max(startTimeMs, Date.now());
        if (status === "error" && !mutableAttrs["error.type"]) {
          mutableAttrs["error.type"] = errorMessage?.startsWith("refused:") ? "refusal" : "runtime_error";
        }
        const finalSpan = {
          traceId: context.traceId,
          spanId: context.spanId,
          parentSpanId: context.parentSpanId,
          name,
          kind: opts.kind ?? "INTERNAL",
          endpointKind: opts.endpointKind,
          endpointId: opts.endpointId,
          startTimeMs,
          endTimeMs,
          durationMs: Math.max(0, endTimeMs - startTimeMs),
          status,
          ...errorMessage ? { errorMessage } : {},
          attributes: { ...mutableAttrs },
          events: [...spanEvents]
        };
        if (!ended) {
          ended = true;
          recordSpan(finalSpan);
        }
        return finalSpan;
      }
    };
  }
  subscribe(listener, filter) {
    const entry = { filter, fn: listener };
    this.listeners.add(entry);
    return () => {
      this.listeners.delete(entry);
    };
  }
  subscribeSpans(listener) {
    this.spanListeners.add(listener);
    return () => {
      this.spanListeners.delete(listener);
    };
  }
  getRecentEvents(filter) {
    if (!filter) return [...this.events];
    return this.events.filter((event) => {
      if (filter.endpointKind && filter.endpointKind !== event.endpointKind) return false;
      if (filter.endpointId && filter.endpointId !== event.endpointId) return false;
      if (filter.namePrefix && !event.name.startsWith(filter.namePrefix)) return false;
      return true;
    });
  }
  getRecentSpans(endpointId) {
    if (!endpointId) return [...this.spans];
    return this.spans.filter((s) => s.endpointId === endpointId);
  }
  registerEndpoint(handler) {
    const list = this.endpoints.get(handler.endpointId) ?? [];
    list.push(handler);
    list.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    this.endpoints.set(handler.endpointId, list);
    return () => {
      const curr = this.endpoints.get(handler.endpointId);
      if (!curr) return;
      const next = curr.filter((h) => h !== handler);
      if (next.length === 0) {
        this.endpoints.delete(handler.endpointId);
      } else {
        this.endpoints.set(handler.endpointId, next);
      }
    };
  }
  hasEndpoint(endpointId) {
    const list = this.endpoints.get(endpointId);
    return Boolean(list && list.length > 0);
  }
  async dispatchToEndpoint(endpointId, payload, opts) {
    const registered = this.endpoints.get(endpointId)?.[0] ?? opts?.fallbackHandler;
    const parentContext = opts?.parentContext ?? this.activeTraceContext;
    const spanHandle = this.startSpan(`endpoint.dispatch:${endpointId}`, {
      endpointKind: registered?.endpointKind ?? "prism",
      endpointId,
      kind: "CLIENT",
      parentContext,
      attributes: {
        "verdant.endpoint.id": endpointId
      }
    });
    if (!registered) {
      const errMsg = `No active stream endpoint registered for "${endpointId}".`;
      spanHandle.addEvent("endpoint.missing", { "error.message": errMsg }, void 0, "error");
      spanHandle.end("error", errMsg);
      throw new Error(errMsg);
    }
    const timeoutMs = opts?.timeoutMs ?? 15e3;
    let timer = null;
    const abortCtrl = new AbortController();
    const onOuterAbort = () => abortCtrl.abort();
    if (opts?.signal) {
      if (opts.signal.aborted) {
        abortCtrl.abort();
      } else {
        opts.signal.addEventListener("abort", onOuterAbort, { once: true });
      }
    }
    try {
      const dispatchPromise = registered.dispatch(
        payload,
        spanHandle.context,
        abortCtrl.signal,
        opts?.callChain
      );
      const result = await new Promise((resolve5, reject) => {
        if (abortCtrl.signal.aborted) {
          reject(new Error(`Stream dispatch to "${endpointId}" aborted.`));
          return;
        }
        timer = setTimeout(() => {
          abortCtrl.abort();
          reject(new Error(`Stream dispatch to "${endpointId}" timed out after ${timeoutMs}ms.`));
        }, timeoutMs);
        abortCtrl.signal.addEventListener(
          "abort",
          () => reject(new Error(`Stream dispatch to "${endpointId}" aborted.`)),
          { once: true }
        );
        dispatchPromise.then(resolve5, reject);
      });
      spanHandle.addEvent("endpoint.response", { "verdant.response.ok": true }, result, "ok");
      const finalSpan = spanHandle.end("ok");
      return { result, span: finalSpan };
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      spanHandle.addEvent("endpoint.error", { "error.message": errMsg }, void 0, "error");
      spanHandle.end("error", errMsg);
      throw err;
    } finally {
      if (timer !== null) clearTimeout(timer);
      opts?.signal?.removeEventListener("abort", onOuterAbort);
    }
  }
  /**
   * Returns a lightweight `@opentelemetry/api`-compatible tracer (`startActiveSpan`)
   * backed directly by this `ObserverStreamBus` with zero external SDK dependencies.
   * Plugs directly into `prism-code`'s `experimental_tracing({ tracer })` middleware.
   */
  asOtelTracer(opts) {
    const endpointKind = opts?.endpointKind ?? "prism";
    const endpointId = opts?.endpointId ?? "verdant-ui-holo";
    return {
      startActiveSpan: (name, options, fn) => {
        const handle = this.startSpan(name, {
          endpointKind,
          endpointId,
          parentContext: this.activeTraceContext,
          attributes: options?.attributes
        });
        let status = "ok";
        let errMessage;
        let ended = false;
        const adapter = {
          setAttributes: (attrs) => handle.setAttributes(attrs),
          setAttribute: (key, value) => handle.setAttributes({ [key]: value }),
          recordException: (err) => {
            const msg = err instanceof Error ? err.message : String(err);
            status = "error";
            errMessage = msg;
            handle.addEvent("exception", { "exception.message": msg }, void 0, "error");
          },
          setStatus: (st) => {
            if (st.code === 2) {
              status = "error";
              errMessage = st.message ?? errMessage;
            }
          },
          end: () => {
            if (!ended) {
              ended = true;
              handle.end(status, errMessage);
            }
          }
        };
        const prev = this.activeTraceContext;
        this.activeTraceContext = handle.context;
        try {
          const out = fn(adapter);
          if (out && typeof out.then === "function") {
            return Promise.resolve(out).finally(() => {
              this.activeTraceContext = prev;
              adapter.end();
            });
          }
          this.activeTraceContext = prev;
          adapter.end();
          return out;
        } catch (err) {
          adapter.recordException(err);
          this.activeTraceContext = prev;
          adapter.end();
          throw err;
        }
      }
    };
  }
  /** Exports recent spans and events in standard OTLP/JSON 1.x format. */
  toOtlpJson(endpointId, identity) {
    const resource = {
      attributes: toOtlpAttributes({
        "service.name": "verdant-ui",
        "service.version": identity?.serviceVersion ?? "0.15.0",
        ...identity?.instanceId ? { "service.instance.id": identity.instanceId } : {},
        ...identity?.actorPrismId ? { "user.id": identity.actorPrismId } : {}
      })
    };
    const scope = { name: "verdant-ui.observer-bus", version: "1.0.0" };
    const spans = this.getRecentSpans(endpointId).map((s) => ({
      traceId: s.traceId,
      spanId: s.spanId,
      ...s.parentSpanId ? { parentSpanId: s.parentSpanId } : {},
      name: s.name,
      kind: spanKindCode(s.kind),
      startTimeUnixNano: msToUnixNano(s.startTimeMs),
      endTimeUnixNano: msToUnixNano(s.endTimeMs ?? s.startTimeMs),
      attributes: toOtlpAttributes({
        "verdant.endpoint.kind": s.endpointKind,
        "verdant.endpoint.id": s.endpointId,
        ...s.attributes
      }),
      events: s.events.map((ev) => ({
        timeUnixNano: msToUnixNano(ev.timestampMs),
        name: ev.name,
        attributes: toOtlpAttributes(ev.attributes)
      })),
      status: {
        code: s.status === "ok" ? 1 : s.status === "error" ? 2 : 0,
        ...s.errorMessage ? { message: s.errorMessage } : {}
      }
    }));
    const logRecords = this.getRecentEvents(endpointId ? { endpointId } : void 0).map((ev) => ({
      timeUnixNano: msToUnixNano(ev.timestampMs),
      severityNumber: ev.status === "error" ? 17 : 9,
      severityText: ev.status === "error" ? "ERROR" : "INFO",
      eventName: ev.name,
      traceId: ev.traceId,
      spanId: ev.spanId,
      body: ev.body !== void 0 ? { stringValue: typeof ev.body === "string" ? ev.body : JSON.stringify(ev.body) } : void 0,
      attributes: toOtlpAttributes({
        "verdant.endpoint.kind": ev.endpointKind,
        "verdant.endpoint.id": ev.endpointId,
        ...ev.attributes
      })
    }));
    return {
      resourceSpans: [{ resource, scopeSpans: [{ scope, spans }] }],
      resourceLogs: [{ resource, scopeLogs: [{ scope, logRecords }] }]
    };
  }
  /**
   * Exports W3C OTLP/JSON Lines (`OTEL-SPEC-1.60.0-FILE-EXPORTER`, `Studio.Telemetry` `VS-250..258`):
   * one JSON object per line (`resourceSpans`, `resourceLogs`, `resourceMetrics`) attributed to
   * `service.name = "verdant-ui"`, `service.instance.id`, and `user.id = prism:<actor>`.
   */
  exportOtlpJsonLines(opts) {
    const otlp = this.toOtlpJson(opts?.endpointId, {
      actorPrismId: opts?.actorPrismId ?? "prism:owner",
      instanceId: opts?.instanceId ?? "browser-local",
      serviceVersion: opts?.serviceVersion ?? "0.15.0"
    });
    const recentSpans = this.getRecentSpans(opts?.endpointId);
    const refusalCount = recentSpans.filter(
      (s) => s.status === "error" || s.attributes["error.type"] === "refusal" || s.attributes["verdant.holo_refused"] === true
    ).length;
    const nowNano = msToUnixNano(Date.now());
    const resourceMetrics = [
      {
        resource: {
          attributes: toOtlpAttributes({
            "service.name": "verdant-ui",
            "service.version": opts?.serviceVersion ?? "0.15.0",
            "service.instance.id": opts?.instanceId ?? "browser-local",
            "user.id": opts?.actorPrismId ?? "prism:owner"
          })
        },
        scopeMetrics: [
          {
            scope: { name: "verdant-ui.observer-bus", version: "1.0.0" },
            metrics: [
              {
                name: "verdant.operations.total",
                sum: {
                  isMonotonic: true,
                  aggregationTemporality: 2,
                  dataPoints: [{ timeUnixNano: nowNano, asInt: String(recentSpans.length) }]
                }
              },
              {
                name: "verdant.refusals.total",
                sum: {
                  isMonotonic: true,
                  aggregationTemporality: 2,
                  dataPoints: [{ timeUnixNano: nowNano, asInt: String(refusalCount) }]
                }
              }
            ]
          }
        ]
      }
    ];
    return [
      JSON.stringify({ resourceSpans: otlp.resourceSpans }),
      JSON.stringify({ resourceLogs: otlp.resourceLogs }),
      JSON.stringify({ resourceMetrics })
    ].join("\n") + "\n";
  }
};

// scripts/verdant-mcp-server.ts
init_verdantPairedChatPush();

// node_modules/prism-code/src/errors.mjs
var PrismError = class extends Error {
  /**
   * @param {string} message
   * @param {{ code?: string, check?: string, diagnostic?: string, details?: unknown, verdict?: object, reasons?: object[], cause?: unknown }} [options]
   */
  constructor(message, options = {}) {
    super(message, options.cause === void 0 ? void 0 : { cause: options.cause });
    this.name = new.target.name;
    this.code = options.code ?? new.target.code;
    if (options.check !== void 0) this.check = options.check;
    if (options.diagnostic !== void 0) this.diagnostic = options.diagnostic;
    if (options.details !== void 0) this.details = options.details;
    if (options.verdict !== void 0) this.verdict = options.verdict;
    if (options.reasons !== void 0) this.reasons = options.reasons;
  }
};
PrismError.code = "prism_error";
var PrismCodeError = class extends PrismError {
  constructor(code, message, details = void 0) {
    super(message, { code, details });
  }
};
var VerificationError = class extends PrismError {
};
VerificationError.code = "verification_failed";
var PolicyParseError = class extends VerificationError {
};
PolicyParseError.code = "policy_parse_failed";
var PolicyEvaluationError = class extends VerificationError {
};
PolicyEvaluationError.code = "policy_evaluation_failed";
var PolicyDeniedError = class extends VerificationError {
};
PolicyDeniedError.code = "policy_denied";
var ProofMismatchError = class extends PrismError {
};
ProofMismatchError.code = "proof_mismatch";
var CapabilityDeniedError = class extends PrismError {
};
CapabilityDeniedError.code = "capability_denied";
var WorldMismatchError = class extends PrismError {
};
WorldMismatchError.code = "world_mismatch";
var DeterminismViolationError = class extends PrismError {
};
DeterminismViolationError.code = "determinism_violation";
var ReplayError = class extends PrismError {
};
ReplayError.code = "replay_failed";
var SigningError = class extends PrismError {
};
SigningError.code = "signing_failed";
var SignatureInvalidError = class extends PrismError {
};
SignatureInvalidError.code = "signature_invalid";
var IdentityMismatchError = class extends PrismError {
};
IdentityMismatchError.code = "identity_mismatch";
var TransparencyError = class extends PrismError {
};
TransparencyError.code = "transparency_failed";
var SubjectMismatchError = class extends PrismError {
};
SubjectMismatchError.code = "subject_mismatch";
var AttestationNotFoundError = class extends PrismError {
};
AttestationNotFoundError.code = "attestation_not_found";
var TrustRootError = class extends PrismError {
};
TrustRootError.code = "trust_root_invalid";
var RegistryError = class extends PrismError {
};
RegistryError.code = "registry_failed";
var RegistryAuthError = class extends PrismError {
};
RegistryAuthError.code = "registry_auth_failed";
var ReferrersUnsupportedError = class extends PrismError {
};
ReferrersUnsupportedError.code = "referrers_unsupported";
var ManifestNotFoundError = class extends PrismError {
};
ManifestNotFoundError.code = "manifest_not_found";
var DigestMismatchError = class extends PrismError {
};
DigestMismatchError.code = "digest_mismatch";
var PullVerificationError = class extends PrismError {
};
PullVerificationError.code = "pull_verification_failed";
var ReferenceInvalidError = class extends PrismError {
};
ReferenceInvalidError.code = "reference_invalid";
var ProviderError = class extends PrismError {
};
ProviderError.code = "provider_error";
var ProviderNotFoundError = class extends ProviderError {
};
ProviderNotFoundError.code = "provider_not_found";
var ProviderReplyError = class extends ProviderError {
};
ProviderReplyError.code = "provider_reply_invalid";
var ProviderFailedError = class extends ProviderError {
};
ProviderFailedError.code = "provider_failed";
var ExportMismatchError = class extends PrismError {
};
ExportMismatchError.code = "export_mismatch";
var MiddlewareError = class extends PrismError {
};
MiddlewareError.code = "middleware_failed";
var ERROR_CLASSES = Object.freeze({
  [VerificationError.code]: VerificationError,
  [PolicyParseError.code]: PolicyParseError,
  [PolicyEvaluationError.code]: PolicyEvaluationError,
  [PolicyDeniedError.code]: PolicyDeniedError,
  [ProofMismatchError.code]: ProofMismatchError,
  [CapabilityDeniedError.code]: CapabilityDeniedError,
  [WorldMismatchError.code]: WorldMismatchError,
  [DeterminismViolationError.code]: DeterminismViolationError,
  [ReplayError.code]: ReplayError,
  [SigningError.code]: SigningError,
  [SignatureInvalidError.code]: SignatureInvalidError,
  [IdentityMismatchError.code]: IdentityMismatchError,
  [TransparencyError.code]: TransparencyError,
  [SubjectMismatchError.code]: SubjectMismatchError,
  [AttestationNotFoundError.code]: AttestationNotFoundError,
  [TrustRootError.code]: TrustRootError,
  [RegistryError.code]: RegistryError,
  [RegistryAuthError.code]: RegistryAuthError,
  [ReferrersUnsupportedError.code]: ReferrersUnsupportedError,
  [ManifestNotFoundError.code]: ManifestNotFoundError,
  [DigestMismatchError.code]: DigestMismatchError,
  [PullVerificationError.code]: PullVerificationError,
  [ReferenceInvalidError.code]: ReferenceInvalidError,
  [ProviderNotFoundError.code]: ProviderNotFoundError,
  [ProviderReplyError.code]: ProviderReplyError,
  [ProviderFailedError.code]: ProviderFailedError,
  [ExportMismatchError.code]: ExportMismatchError,
  [MiddlewareError.code]: MiddlewareError
});
var EXIT_CODES = Object.freeze(
  [
    { exit: 0, error: null, meaning: "The guest returned its output." },
    { exit: 1, error: "VerificationError", when: "with a verdict", meaning: "The holo failed check, for an archive, document, provenance or policy reason." },
    { exit: 2, error: "VerificationError", when: "no verdict", meaning: "Check could not reach a verdict: an unreadable policy, a closure, an unknown format revision." },
    { exit: 2, error: "PrismCodeError", meaning: "The artifact was refused, or dispatch refused the request: a bad archive, a request over the guest allocation." },
    { exit: 2, error: "CapabilityDeniedError", meaning: "The world exceeds the granted capabilities, or the runtime denied an import or a resource." },
    { exit: 3, error: "SigningError", meaning: "A signature could not be produced." },
    { exit: 10, error: "ProofMismatchError", meaning: "A proof check failed: the statement is absent, malformed, or about another holo." },
    { exit: 11, error: "WorldMismatchError", meaning: "The guest does not have the interface of its declared world, or the world is not the one pinned." },
    { exit: 12, error: "DeterminismViolationError", meaning: "A replay produced output that differs from the recorded history." },
    { exit: 13, error: "ReplayError", meaning: "A replay could not be carried out, or the replay statement failed." },
    { exit: 1, error: "SignatureInvalidError", meaning: "An attestation did not verify: its signature." },
    { exit: 1, error: "IdentityMismatchError", meaning: "An attestation did not verify: its signer." },
    { exit: 1, error: "TransparencyError", meaning: "An attestation did not verify: its log entry or timestamp." },
    { exit: 1, error: "SubjectMismatchError", meaning: "An attestation did not verify: its subject." },
    { exit: 1, error: "AttestationNotFoundError", meaning: "An attestation did not verify: there is none." },
    { exit: 1, error: "TrustRootError", meaning: "An attestation did not verify: the trusted root is unusable." },
    { exit: 1, error: "PolicyDeniedError", when: "with a verdict", meaning: "A policy rule denied the holo." },
    { exit: 2, error: "PolicyParseError", when: "no verdict", meaning: "A policy did not parse." },
    { exit: 2, error: "PolicyEvaluationError", when: "no verdict", meaning: "A policy could not be evaluated." },
    { exit: 2, error: "RegistryError", meaning: "The registry or store failed." },
    { exit: 2, error: "RegistryAuthError", meaning: "The registry refused the credentials." },
    { exit: 2, error: "ReferrersUnsupportedError", meaning: "No referrers API or tag." },
    { exit: 2, error: "ManifestNotFoundError", meaning: "The reference names nothing." },
    { exit: 1, error: "DigestMismatchError", meaning: "Bytes differ from their digest." },
    { exit: 1, error: "PullVerificationError", meaning: "A pulled holo failed verification." },
    { exit: 1, error: "ReferenceInvalidError", meaning: "Not a registry or store reference." },
    { exit: 2, error: "ProviderNotFoundError", meaning: "No provider on the PATH." },
    { exit: 2, error: "ProviderReplyError", meaning: "A provider broke the protocol." },
    { exit: 2, error: "ProviderFailedError", meaning: "A provider failed." },
    { exit: 2, error: "ExportMismatchError", meaning: "A browser export differs from its release." },
    { exit: 1, error: "MiddlewareError", meaning: "A middleware threw something untyped." },
    { exit: 1, error: "PrismError", meaning: "Any other typed error." },
    { exit: 70, error: "anything else", meaning: "Dispatch threw something untyped: a guest trap, or a bug in the runtime." }
  ].map(Object.freeze)
);
function fail(code, message, details) {
  throw new PrismCodeError(code, message, details);
}

// node_modules/prism-code/src/blake3.mjs
var IV2 = new Uint32Array([
  1779033703,
  3144134277,
  1013904242,
  2773480762,
  1359893119,
  2600822924,
  528734635,
  1541459225
]);
var MSG_PERMUTATION = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
var SCHEDULE = (() => {
  const rows = [[...Array(16).keys()]];
  for (let round2 = 1; round2 < 7; round2++) rows.push(MSG_PERMUTATION.map((from) => rows[round2 - 1][from]));
  return Uint8Array.from(rows.flat());
})();
var BLOCK_LEN = 64;
var BLOCKS_IN_CHUNK = 16;
var CHUNK_START3 = 1;
var CHUNK_END3 = 2;
var PARENT3 = 4;
var ROOT4 = 8;
var TWO_32 = 4294967296;
function compress3(cv, cvAt, m, counterLow, counterHigh, blockLen, flags, out, outAt, wide) {
  let s0 = cv[cvAt + 0] | 0;
  let s1 = cv[cvAt + 1] | 0;
  let s2 = cv[cvAt + 2] | 0;
  let s3 = cv[cvAt + 3] | 0;
  let s4 = cv[cvAt + 4] | 0;
  let s5 = cv[cvAt + 5] | 0;
  let s6 = cv[cvAt + 6] | 0;
  let s7 = cv[cvAt + 7] | 0;
  let s8 = IV2[0] | 0;
  let s9 = IV2[1] | 0;
  let s10 = IV2[2] | 0;
  let s11 = IV2[3] | 0;
  let s12 = counterLow | 0;
  let s13 = counterHigh | 0;
  let s14 = blockLen | 0;
  let s15 = flags | 0;
  for (let at = 0; at < 112; at += 16) {
    s0 = s0 + s4 + m[SCHEDULE[at + 0]] | 0;
    s12 ^= s0;
    s12 = s12 >>> 16 | s12 << 16;
    s8 = s8 + s12 | 0;
    s4 ^= s8;
    s4 = s4 >>> 12 | s4 << 20;
    s0 = s0 + s4 + m[SCHEDULE[at + 1]] | 0;
    s12 ^= s0;
    s12 = s12 >>> 8 | s12 << 24;
    s8 = s8 + s12 | 0;
    s4 ^= s8;
    s4 = s4 >>> 7 | s4 << 25;
    s1 = s1 + s5 + m[SCHEDULE[at + 2]] | 0;
    s13 ^= s1;
    s13 = s13 >>> 16 | s13 << 16;
    s9 = s9 + s13 | 0;
    s5 ^= s9;
    s5 = s5 >>> 12 | s5 << 20;
    s1 = s1 + s5 + m[SCHEDULE[at + 3]] | 0;
    s13 ^= s1;
    s13 = s13 >>> 8 | s13 << 24;
    s9 = s9 + s13 | 0;
    s5 ^= s9;
    s5 = s5 >>> 7 | s5 << 25;
    s2 = s2 + s6 + m[SCHEDULE[at + 4]] | 0;
    s14 ^= s2;
    s14 = s14 >>> 16 | s14 << 16;
    s10 = s10 + s14 | 0;
    s6 ^= s10;
    s6 = s6 >>> 12 | s6 << 20;
    s2 = s2 + s6 + m[SCHEDULE[at + 5]] | 0;
    s14 ^= s2;
    s14 = s14 >>> 8 | s14 << 24;
    s10 = s10 + s14 | 0;
    s6 ^= s10;
    s6 = s6 >>> 7 | s6 << 25;
    s3 = s3 + s7 + m[SCHEDULE[at + 6]] | 0;
    s15 ^= s3;
    s15 = s15 >>> 16 | s15 << 16;
    s11 = s11 + s15 | 0;
    s7 ^= s11;
    s7 = s7 >>> 12 | s7 << 20;
    s3 = s3 + s7 + m[SCHEDULE[at + 7]] | 0;
    s15 ^= s3;
    s15 = s15 >>> 8 | s15 << 24;
    s11 = s11 + s15 | 0;
    s7 ^= s11;
    s7 = s7 >>> 7 | s7 << 25;
    s0 = s0 + s5 + m[SCHEDULE[at + 8]] | 0;
    s15 ^= s0;
    s15 = s15 >>> 16 | s15 << 16;
    s10 = s10 + s15 | 0;
    s5 ^= s10;
    s5 = s5 >>> 12 | s5 << 20;
    s0 = s0 + s5 + m[SCHEDULE[at + 9]] | 0;
    s15 ^= s0;
    s15 = s15 >>> 8 | s15 << 24;
    s10 = s10 + s15 | 0;
    s5 ^= s10;
    s5 = s5 >>> 7 | s5 << 25;
    s1 = s1 + s6 + m[SCHEDULE[at + 10]] | 0;
    s12 ^= s1;
    s12 = s12 >>> 16 | s12 << 16;
    s11 = s11 + s12 | 0;
    s6 ^= s11;
    s6 = s6 >>> 12 | s6 << 20;
    s1 = s1 + s6 + m[SCHEDULE[at + 11]] | 0;
    s12 ^= s1;
    s12 = s12 >>> 8 | s12 << 24;
    s11 = s11 + s12 | 0;
    s6 ^= s11;
    s6 = s6 >>> 7 | s6 << 25;
    s2 = s2 + s7 + m[SCHEDULE[at + 12]] | 0;
    s13 ^= s2;
    s13 = s13 >>> 16 | s13 << 16;
    s8 = s8 + s13 | 0;
    s7 ^= s8;
    s7 = s7 >>> 12 | s7 << 20;
    s2 = s2 + s7 + m[SCHEDULE[at + 13]] | 0;
    s13 ^= s2;
    s13 = s13 >>> 8 | s13 << 24;
    s8 = s8 + s13 | 0;
    s7 ^= s8;
    s7 = s7 >>> 7 | s7 << 25;
    s3 = s3 + s4 + m[SCHEDULE[at + 14]] | 0;
    s14 ^= s3;
    s14 = s14 >>> 16 | s14 << 16;
    s9 = s9 + s14 | 0;
    s4 ^= s9;
    s4 = s4 >>> 12 | s4 << 20;
    s3 = s3 + s4 + m[SCHEDULE[at + 15]] | 0;
    s14 ^= s3;
    s14 = s14 >>> 8 | s14 << 24;
    s9 = s9 + s14 | 0;
    s4 ^= s9;
    s4 = s4 >>> 7 | s4 << 25;
  }
  if (wide) {
    out[outAt + 8] = s8 ^ cv[cvAt + 0];
    out[outAt + 9] = s9 ^ cv[cvAt + 1];
    out[outAt + 10] = s10 ^ cv[cvAt + 2];
    out[outAt + 11] = s11 ^ cv[cvAt + 3];
    out[outAt + 12] = s12 ^ cv[cvAt + 4];
    out[outAt + 13] = s13 ^ cv[cvAt + 5];
    out[outAt + 14] = s14 ^ cv[cvAt + 6];
    out[outAt + 15] = s15 ^ cv[cvAt + 7];
  }
  out[outAt + 0] = s0 ^ s8;
  out[outAt + 1] = s1 ^ s9;
  out[outAt + 2] = s2 ^ s10;
  out[outAt + 3] = s3 ^ s11;
  out[outAt + 4] = s4 ^ s12;
  out[outAt + 5] = s5 ^ s13;
  out[outAt + 6] = s6 ^ s14;
  out[outAt + 7] = s7 ^ s15;
}
function loadBlock(m, bytes, at) {
  for (let i = 0, o = at; i < 16; i++, o += 4) m[i] = bytes[o] | bytes[o + 1] << 8 | bytes[o + 2] << 16 | bytes[o + 3] << 24;
}
var Blake3 = class {
  constructor() {
    this.cv = Uint32Array.from(IV2);
    this.blocks = 0;
    this.chunks = 0;
    this.block = new Uint8Array(BLOCK_LEN);
    this.blockLen = 0;
    this.stack = new Uint32Array(8 * 54);
    this.depth = 0;
    this.m = new Uint32Array(16);
    this.pair = new Uint32Array(16);
    this.top = new Uint32Array(8);
  }
  /** Compress the block at `bytes[at..]`, which more input follows. */
  full(bytes, at) {
    const m = this.m;
    loadBlock(m, bytes, at);
    const low = this.chunks >>> 0;
    const high = this.chunks / TWO_32 >>> 0;
    const start = this.blocks === 0 ? CHUNK_START3 : 0;
    if (this.blocks < BLOCKS_IN_CHUNK - 1) {
      compress3(this.cv, 0, m, low, high, BLOCK_LEN, start, this.cv, 0, false);
      this.blocks++;
      return;
    }
    const top = this.top;
    compress3(this.cv, 0, m, low, high, BLOCK_LEN, start | CHUNK_END3, top, 0, false);
    const pair = this.pair;
    for (let total = this.chunks + 1; total % 2 === 0; total /= 2) {
      this.depth--;
      pair.set(this.stack.subarray(this.depth * 8, this.depth * 8 + 8), 0);
      pair.set(top, 8);
      compress3(IV2, 0, pair, 0, 0, BLOCK_LEN, PARENT3, top, 0, false);
    }
    this.stack.set(top, this.depth * 8);
    this.depth++;
    this.cv.set(IV2);
    this.blocks = 0;
    this.chunks++;
  }
  update(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    const end = bytes.length;
    let at = 0;
    while (at < end) {
      if (this.blockLen === BLOCK_LEN) {
        this.full(this.block, 0);
        this.blockLen = 0;
      }
      if (this.blockLen === 0) for (; end - at > BLOCK_LEN; at += BLOCK_LEN) this.full(bytes, at);
      const take = Math.min(BLOCK_LEN - this.blockLen, end - at);
      this.block.set(bytes.subarray(at, at + take), this.blockLen);
      this.blockLen += take;
      at += take;
    }
    return this;
  }
  /** The digest of what was read so far. Reading may go on after it. */
  digest(length = 32) {
    const last = new Uint8Array(BLOCK_LEN);
    last.set(this.block.subarray(0, this.blockLen));
    const m = new Uint32Array(16);
    loadBlock(m, last, 0);
    let cv = Uint32Array.from(this.cv);
    let low = this.chunks >>> 0;
    let high = this.chunks / TWO_32 >>> 0;
    let blockLen = this.blockLen;
    let flags = (this.blocks === 0 ? CHUNK_START3 : 0) | CHUNK_END3;
    for (let d = this.depth - 1; d >= 0; d--) {
      const right = new Uint32Array(8);
      compress3(cv, 0, m, low, high, blockLen, flags, right, 0, false);
      m.set(this.stack.subarray(d * 8, d * 8 + 8), 0);
      m.set(right, 8);
      cv = IV2;
      low = 0;
      high = 0;
      blockLen = BLOCK_LEN;
      flags = PARENT3;
    }
    const out = new Uint8Array(length);
    const words2 = new Uint32Array(16);
    for (let written = 0, block2 = 0; written < length; block2++) {
      compress3(cv, 0, m, block2 >>> 0, block2 / TWO_32 >>> 0, blockLen, flags | ROOT4, words2, 0, true);
      for (let i = 0; i < 16 && written < length; i++) {
        const w = words2[i];
        for (let b = 0; b < 4 && written < length; b++) out[written++] = w >>> 8 * b & 255;
      }
    }
    return out;
  }
};
function blake32(bytes, length = 32) {
  return new Blake3().update(bytes).digest(length);
}
var HEX = Array.from({ length: 256 }, (_, b) => b.toString(16).padStart(2, "0"));
function toHex2(bytes) {
  let s = "";
  for (const b of bytes) s += HEX[b];
  return s;
}
function blake3Hex2(bytes) {
  return toHex2(blake32(bytes));
}
function kappa(bytes) {
  return `blake3:${blake3Hex2(bytes)}`;
}

// node_modules/prism-code/src/sha256.mjs
var K = Uint32Array.of(
  1116352408,
  1899447441,
  3049323471,
  3921009573,
  961987163,
  1508970993,
  2453635748,
  2870763221,
  3624381080,
  310598401,
  607225278,
  1426881987,
  1925078388,
  2162078206,
  2614888103,
  3248222580,
  3835390401,
  4022224774,
  264347078,
  604807628,
  770255983,
  1249150122,
  1555081692,
  1996064986,
  2554220882,
  2821834349,
  2952996808,
  3210313671,
  3336571891,
  3584528711,
  113926993,
  338241895,
  666307205,
  773529912,
  1294757372,
  1396182291,
  1695183700,
  1986661051,
  2177026350,
  2456956037,
  2730485921,
  2820302411,
  3259730800,
  3345764771,
  3516065817,
  3600352804,
  4094571909,
  275423344,
  430227734,
  506948616,
  659060556,
  883997877,
  958139571,
  1322822218,
  1537002063,
  1747873779,
  1955562222,
  2024104815,
  2227730452,
  2361852424,
  2428436474,
  2756734187,
  3204031479,
  3329325298
);
var rotr = (x, n) => x >>> n | x << 32 - n;
function sha256HexSync2(bytes) {
  const padded = new Uint8Array(bytes.length + 72 & ~63);
  padded.set(bytes);
  padded[bytes.length] = 128;
  const view = new DataView(padded.buffer);
  view.setUint32(padded.length - 8, Math.floor(bytes.length / 2 ** 29));
  view.setUint32(padded.length - 4, bytes.length << 3 >>> 0);
  const h = Uint32Array.of(1779033703, 3144134277, 1013904242, 2773480762, 1359893119, 2600822924, 528734635, 1541459225);
  const w = new Uint32Array(64);
  for (let block2 = 0; block2 < padded.length; block2 += 64) {
    for (let t = 0; t < 16; t += 1) w[t] = view.getUint32(block2 + t * 4);
    for (let t = 16; t < 64; t += 1) {
      const s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ w[t - 15] >>> 3;
      const s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ w[t - 2] >>> 10;
      w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    let [a, b, c, d, e, f, g2, i] = h;
    for (let t = 0; t < 64; t += 1) {
      const t1 = i + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + (e & f ^ ~e & g2) + K[t] + w[t] | 0;
      const t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + (a & b ^ a & c ^ b & c) | 0;
      i = g2;
      g2 = f;
      f = e;
      e = d + t1 | 0;
      d = c;
      c = b;
      b = a;
      a = t1 + t2 | 0;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g2;
    h[7] += i;
  }
  let s = "";
  for (const word of h) s += word.toString(16).padStart(8, "0");
  return s;
}

// node_modules/prism-code/src/uorc.mjs
var MAGIC = Uint8Array.of(85, 79, 82, 67, 2, 1);
var MAGIC_V6 = Uint8Array.of(85, 79, 82, 67, 2, 2);
var SEAL_LENGTH = 32;
var APPLICATION_BUDGET = Object.freeze({ objects: 16, bytes: 2 ** 30 });
var TAG = new TextEncoder().encode("UORC-SHA256-CHAIN-v1\0");
function fromHex2(hex3) {
  const out = new Uint8Array(hex3.length / 2);
  for (let i = 0; i < out.length; i += 1) out[i] = parseInt(hex3.slice(2 * i, 2 * i + 2), 16);
  return out;
}
function concat2(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}
var sha2562 = (parts) => fromHex2(sha256HexSync2(concat2(parts)));
function kappa2(bytes) {
  return `sha256:${sha256HexSync2(bytes)}`;
}
var noFormat = (format) => fail("archive.version", `there is no holo format ${format}`);
function labelOf(format, bytes) {
  if (format === 6) return kappa(bytes);
  if (format === 5) return kappa2(bytes);
  return noFormat(format);
}
function formatOf(bytes) {
  if (bytes.length < 6 || !equal2(bytes.subarray(0, 5), MAGIC.subarray(0, 5))) return null;
  return bytes[5] === 1 ? 5 : bytes[5] === 2 ? 6 : null;
}
function sealOf(format, preimage) {
  if (format === 6) return blake32(preimage);
  if (format === 5) return chain(preimage);
  return noFormat(format);
}
var sealName = (format) => format === 6 ? "BLAKE3" : "UORC-SHA256-CHAIN-v1";
function isUorc(bytes) {
  return bytes.length >= 4 && bytes[0] === 85 && bytes[1] === 79 && bytes[2] === 82 && bytes[3] === 67;
}
function chain(preimage) {
  let c = sha2562([TAG, Uint8Array.of(0)]);
  const whole = preimage.length - preimage.length % 64;
  for (let at = 0; at < whole; at += 64) c = sha2562([TAG, Uint8Array.of(1), c, preimage.subarray(at, at + 64)]);
  const tail = preimage.subarray(whole);
  return sha2562([TAG, Uint8Array.of(2), c, Uint8Array.of(tail.length), tail]);
}
function readUleb(bytes, at) {
  let value = 0;
  let scale = 1;
  const start = at;
  for (; ; ) {
    if (at >= bytes.length || at - start > 7) return null;
    const byte = bytes[at];
    at += 1;
    value += (byte & 127) * scale;
    scale *= 128;
    if (byte < 128) {
      if (byte === 0 && at - start > 1) return null;
      if (!Number.isSafeInteger(value)) return null;
      return [value, at];
    }
  }
}
function equal2(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}
function layout(bytes, budget = APPLICATION_BUDGET) {
  const format = formatOf(bytes);
  if (format === null) fail("archive.magic", "a holo v5 or v6 file is a UORC archive (format 2, profile 1 or 2)");
  if (bytes.length < 8 + SEAL_LENGTH) fail("archive.bounds", "UORC archive is truncated");
  const preimage = bytes.subarray(0, bytes.length - SEAL_LENGTH);
  const seal = bytes.subarray(bytes.length - SEAL_LENGTH);
  const sealed = equal2(sealOf(format, preimage), seal);
  if (preimage[6] !== 0 || preimage[7] !== 0) fail("archive.bounds", "a holo is a self-contained archive whose objects are stored raw");
  let read = readUleb(preimage, 8);
  if (!read) fail("archive.bounds", "object count is not a ULEB128");
  const [count] = read;
  let at = read[1];
  if (count === 0 || count > budget.objects) fail("archive.bounds", `archive declares ${count} objects; a holo holds 1 to ${budget.objects}`);
  const lengths = [];
  let total = 0;
  for (let i = 0; i < count; i += 1) {
    read = readUleb(preimage, at);
    if (!read) fail("archive.bounds", "object length is not a ULEB128");
    total += read[0];
    if (total > budget.bytes) fail("archive.bounds", "archive exceeds the decode budget");
    lengths.push(read[0]);
    at = read[1];
  }
  read = readUleb(preimage, at);
  if (!read) fail("archive.bounds", "body length is not a ULEB128");
  const [bodyLength, start] = read;
  if (bodyLength !== total || preimage.length - start !== total) {
    fail("archive.bounds", "body length disagrees with the objects or the archive has trailing bytes");
  }
  const objects = [];
  let offset = start;
  for (const length of lengths) {
    objects.push({ offset, length, bytes: preimage.subarray(offset, offset + length) });
    offset += length;
  }
  return { format, objects, sealed, seal, preimage };
}
function readObjects(bytes, budget = APPLICATION_BUDGET) {
  const format = formatOf(bytes);
  if (format !== null && bytes.length >= SEAL_LENGTH) {
    const preimage = bytes.subarray(0, bytes.length - SEAL_LENGTH);
    if (!equal2(sealOf(format, preimage), bytes.subarray(bytes.length - SEAL_LENGTH))) {
      throw new DigestMismatchError(`integrity failure: the holo was altered: its ${sealName(format)} seal does not match`, { check: "holo.integrity" });
    }
  }
  return layout(bytes, budget).objects.map((object) => object.bytes);
}

// node_modules/prism-code/src/archive.mjs
var MAGIC2 = "HOLO";
var VERSION = 4;
var MANIFEST_SCHEMA_V5 = "prism/holo/5";
var PROVENANCE_SCHEMA_V5 = "prismpm/model-provenance/2";
var MANIFEST_SCHEMA_V6 = "prism/holo/6";
var PROVENANCE_SCHEMA_V6 = "prismpm/model-provenance/3";
var EVALUATOR_PROVENANCE_SCHEMA = "prismpm/evaluator-provenance/1";
var MANIFEST_SCHEMA = { 5: MANIFEST_SCHEMA_V5, 6: MANIFEST_SCHEMA_V6 };
var OPTIONAL_ROLES_V6 = Object.freeze(["snapshot", "sources"]);
var SOURCES_SCHEMA = "prism/model-sources/1";
var SNAPSHOT_SOURCE_KIND = "lexlean-semantic-snapshot";
var SOURCE_FILES = Object.freeze(["prism.toml", "lexlean.toml", "lexlean.lock", "lakefile.toml", "lean-toolchain", "lake-manifest.json"]);
function isSourcePath(path) {
  if (typeof path !== "string" || path.length === 0 || path.length > 1024 || path.includes("\\") || /[\u0000-\u001f]/.test(path)) return false;
  const parts = path.split("/");
  if (parts.some((part) => part === "" || part === "." || part === "..")) return false;
  if (SOURCE_FILES.includes(path)) return true;
  if (parts[0] === "src" && parts.length >= 2 && path.endsWith(".lex.tex") && parts[parts.length - 1] !== ".lex.tex") return true;
  return parts[0] === "language" && parts.length >= 2;
}
var byBytes = (a, b) => {
  const x = new TextEncoder().encode(a);
  const y = new TextEncoder().encode(b);
  for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return x[i] - y[i];
  return x.length - y.length;
};
function readSources(bytes) {
  let objects;
  try {
    objects = readObjects(bytes, { objects: 4097, bytes: 2 ** 28 });
  } catch (cause) {
    fail("archive.sources", `the sources object does not read: ${cause.message}`);
  }
  if (bytes[5] !== 2) fail("archive.sources", "the sources object is not a holo v6 container");
  let index;
  try {
    index = JSON.parse(decoder.decode(objects[0]));
  } catch {
    fail("archive.sources", "the sources index is not JSON");
  }
  if (canonicalJson2(index) !== decoder.decode(objects[0]) || index?.schema !== SOURCES_SCHEMA || !Array.isArray(index.files) || Object.keys(index).length !== 2) {
    fail("archive.sources", `the sources index is not canonical ${SOURCES_SCHEMA}`);
  }
  if (index.files.length === 0) fail("archive.sources", "the sources index lists no file");
  if (index.files.length !== objects.length - 1) fail("archive.sources", "the sources index and the container hold different numbers of files");
  return index.files.map((file, i) => {
    if (!file || typeof file !== "object" || Object.keys(file).sort().join() !== "kappa,length,path") fail("archive.sources", `sources file ${i} is not { path, kappa, length }`);
    if (!isSourcePath(file.path)) fail("archive.sources", `sources file ${JSON.stringify(file.path)} is not a file that decides the model`);
    if (i > 0 && byBytes(index.files[i - 1].path, file.path) >= 0) fail("archive.sources", "the sources paths are not unique and sorted by their bytes");
    const content = objects[i + 1];
    if (file.kappa !== labelOf(6, content) || file.length !== content.length) fail("archive.sources", `sources file ${file.path} is not the bytes the index names`);
    return { path: file.path, bytes: content };
  });
}
function optionalRolesOf(manifest) {
  const listed = new Set(Array.isArray(manifest?.objects) ? manifest.objects.map((row) => row?.role) : []);
  return OPTIONAL_ROLES_V6.filter((role) => listed.has(role));
}
var PROVENANCE_SCHEMA = { 5: PROVENANCE_SCHEMA_V5, 6: PROVENANCE_SCHEMA_V6 };
var ROLES_V5 = Object.freeze(["manifest", "source-manifest", "provenance", "capabilities", "guest", "view", "model"]);
var ROLE_ATTESTATIONS = "attestations";
var KIND = Object.freeze({ APP_MANIFEST: 15, METADATA: 8, EXTENSION: 14, CONTENT_BLOB: 16 });
var LABEL_LENGTH = 71;
var FOOTER_LENGTH = 32;
var HEADER_LENGTH = 10;
var TABLE_ENTRY_LENGTH = 24;
var DIRECTORY_EXTENSION = "https://hologram.foundation/extension/application-directory/v1";
var MODEL_EXTENSION = "https://uor.foundation/extension/prismpm-model/v1";
var APP_MANIFEST_URI = "https://hologram.foundation/realization/app-manifest";
var MANIFEST_LENGTH = 356;
var MANIFEST_PREFIX_LENGTH = 57;
var MANIFEST_SUFFIX_HEX = "5200000000000000020000000008000000686f6c6f5f72756e1a000000686f6c6f6772616d3a67756573742f636f72652d7761736d4031030a000000696e6465782e68746d6c08000000706f727461626c6500000000";
var decoder = new TextDecoder("utf-8", { fatal: true });
function asBytes(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  fail("archive.input", "expected bytes (Uint8Array or ArrayBuffer)");
}
function u64(view, offset) {
  const value = view.getBigUint64(offset, true);
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) fail("archive.bounds", `field at ${offset} exceeds 2^53`);
  return Number(value);
}
function isLabel(bytes) {
  if (bytes.length !== LABEL_LENGTH) return false;
  for (let i = 0; i < 7; i++) if (bytes[i] !== "blake3:".charCodeAt(i)) return false;
  for (let i = 7; i < LABEL_LENGTH; i++) {
    const c = bytes[i];
    if (!(c >= 48 && c <= 57 || c >= 97 && c <= 102)) return false;
  }
  return true;
}
function parseArchive(source) {
  const bytes = asBytes(source);
  if (isUorc(bytes)) return parseArchiveV5(bytes);
  if (bytes.length < HEADER_LENGTH + FOOTER_LENGTH) fail("archive.bounds", "archive shorter than header and footer");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== MAGIC2) fail("archive.magic", `expected magic ${MAGIC2}, found ${JSON.stringify(magic)}`);
  const version = view.getUint16(4, true);
  if (version !== VERSION) fail("archive.version", `expected physical version ${VERSION}, found ${version}`);
  const flags = view.getUint16(6, true);
  if (flags !== 0) fail("archive.flags", `expected flags 0, found ${flags}`);
  const count = view.getUint16(8, true);
  const tableEnd = HEADER_LENGTH + count * TABLE_ENTRY_LENGTH;
  const bodyEnd = bytes.length - FOOTER_LENGTH;
  if (tableEnd > bodyEnd) fail("archive.bounds", `section table of ${count} entries overruns the archive`);
  const sections = [];
  let cursor = tableEnd;
  for (let i = 0; i < count; i++) {
    const at = HEADER_LENGTH + i * TABLE_ENTRY_LENGTH;
    const kind = u64(view, at);
    const offset = u64(view, at + 8);
    const length = u64(view, at + 16);
    if (offset !== cursor) fail("archive.bounds", `section ${i} starts at ${offset}, expected ${cursor}`);
    if (offset + length > bodyEnd) fail("archive.bounds", `section ${i} overruns the archive body`);
    sections.push({ index: i, kind, offset, length, body: bytes.subarray(offset, offset + length) });
    cursor = offset + length;
  }
  if (cursor !== bodyEnd) fail("archive.bounds", `sections end at ${cursor}, body ends at ${bodyEnd}`);
  const body = bytes.subarray(0, bodyEnd);
  const footer = blake3HexOf(bytes.subarray(bodyEnd));
  const fingerprint = blake3Hex2(body);
  const labelMismatches = [];
  const text = (slice, check, what) => {
    try {
      return decoder.decode(slice);
    } catch {
      if (footer !== fingerprint) {
        throw new DigestMismatchError(`integrity failure: the holo was altered: the footer is not the BLAKE3 of the body, and ${what} is not UTF-8`, { check: "holo.integrity" });
      }
      return fail(check, `${what} is not UTF-8`);
    }
  };
  let manifest = null;
  let metadata = null;
  const extensions = [];
  const blobs = [];
  try {
    for (const section of sections) {
      const b = section.body;
      switch (section.kind) {
        case KIND.APP_MANIFEST: {
          if (b.length !== MANIFEST_LENGTH) fail("archive.manifest", `application manifest is ${b.length} bytes, expected ${MANIFEST_LENGTH}`);
          const nul = b.indexOf(0);
          if (nul !== MANIFEST_PREFIX_LENGTH - 5) fail("archive.manifest", "application manifest URI has the wrong length");
          const uri = text(b.subarray(0, nul), "archive.manifest", "the application manifest URI");
          if (uri !== APP_MANIFEST_URI) fail("archive.manifest", `application manifest URI is ${uri}`);
          const labelCount = new DataView(b.buffer, b.byteOffset + nul + 1, 4).getUint32(0, true);
          if (labelCount !== 3) fail("archive.manifest", `application manifest declares ${labelCount} labels, expected 3`);
          const labels = [];
          for (let i = 0; i < 3; i++) {
            const label = b.subarray(MANIFEST_PREFIX_LENGTH + i * LABEL_LENGTH, MANIFEST_PREFIX_LENGTH + (i + 1) * LABEL_LENGTH);
            if (!isLabel(label)) fail("archive.manifest", `application manifest label ${i} is not a blake3 label`);
            labels.push(decoder.decode(label));
          }
          const suffix = b.subarray(MANIFEST_PREFIX_LENGTH + 3 * LABEL_LENGTH);
          if (blake3HexOf(suffix) !== MANIFEST_SUFFIX_HEX) fail("archive.manifest", "application manifest layer suffix is not the Wire constant");
          if (manifest) fail("archive.manifest", "more than one application manifest");
          manifest = { uri, labels, suffix, section: section.index };
          break;
        }
        case KIND.METADATA: {
          if (metadata) fail("archive.metadata", "more than one metadata section");
          metadata = { text: text(b, "archive.metadata", `metadata section ${section.index}`), section: section.index };
          break;
        }
        case KIND.EXTENSION: {
          if (b.length < 2) fail("archive.extension", "extension shorter than its name length");
          const nameLength = b[0] | b[1] << 8;
          if (2 + nameLength > b.length) fail("archive.extension", "extension name overruns the section");
          const name = text(b.subarray(2, 2 + nameLength), "archive.extension", `the name of extension section ${section.index}`);
          const payload = b.subarray(2 + nameLength);
          extensions.push({ name, payload, text: text(payload, "archive.extension", `extension ${name}`), section: section.index });
          break;
        }
        case KIND.CONTENT_BLOB: {
          if (b.length < LABEL_LENGTH) fail("archive.blob", "content blob shorter than its label");
          const labelBytes = b.subarray(0, LABEL_LENGTH);
          if (!isLabel(labelBytes)) fail("archive.blob", `content blob ${blobs.length} has no blake3 label`);
          const label = decoder.decode(labelBytes);
          const content = b.subarray(LABEL_LENGTH);
          const actual = kappa(content);
          if (actual !== label) labelMismatches.push({ section: section.index, label, actual });
          blobs.push({ label, content, section: section.index });
          break;
        }
        default:
          fail("archive.kind", `unknown section kind ${section.kind} at section ${section.index}`);
      }
    }
    if (!manifest) fail("archive.manifest", "no application manifest section");
  } catch (error) {
    if (footer !== fingerprint && error?.code !== DigestMismatchError.code && !(error instanceof DigestMismatchError)) {
      throw new DigestMismatchError(`integrity failure: the holo was altered: the footer is not the BLAKE3 of the body (${error.code ?? "parse"}: ${error.message})`, { check: "holo.integrity", cause: error });
    }
    throw error;
  }
  return {
    bytes,
    body,
    version,
    flags,
    sections,
    manifest,
    metadata,
    extensions,
    blobs,
    footer,
    fingerprint,
    verification: {
      footer: footer === fingerprint,
      labels: labelMismatches.length === 0,
      labelMismatches
    }
  };
}
var hexOf2 = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
function parseArchiveV5(bytes) {
  const { format, objects, sealed, seal, preimage } = layout(bytes);
  const kappa3 = (object) => labelOf(format, object);
  let optional = [];
  if (format === 6 && objects.length > 0) {
    try {
      optional = optionalRolesOf(JSON.parse(decoder.decode(objects[0].bytes)));
    } catch {
      optional = [];
    }
  }
  const base = ROLES_V5.length + optional.length;
  if (objects.length !== base && objects.length !== base + 1) {
    fail("archive.bounds", `a v${format} application holo holds ${base} objects, or ${base + 1} when signed; this one holds ${objects.length}`);
  }
  const roles = [...ROLES_V5, ...optional, ROLE_ATTESTATIONS];
  const sections = objects.map((object, index) => ({ index, kind: roles[index], offset: object.offset, length: object.length, body: object.bytes }));
  const text = (slice, what) => {
    try {
      return decoder.decode(slice);
    } catch {
      if (!sealed) throw new DigestMismatchError(`integrity failure: the holo was altered: its seal does not match, and ${what} is not UTF-8`, { check: "holo.integrity" });
      return fail("archive.manifest", `${what} is not UTF-8`);
    }
  };
  const manifestText = text(objects[0].bytes, "the manifest");
  let holoManifest;
  try {
    holoManifest = JSON.parse(manifestText);
  } catch (error) {
    if (!sealed) throw new DigestMismatchError("integrity failure: the holo was altered: its seal does not match", { check: "holo.integrity", cause: error });
    fail("archive.manifest", `the manifest is not JSON: ${error.message}`);
  }
  if (holoManifest?.schema !== MANIFEST_SCHEMA[format]) fail("archive.manifest", `the manifest schema is ${JSON.stringify(holoManifest?.schema)}, expected ${MANIFEST_SCHEMA[format]}`);
  const layer = (kind) => Array.isArray(holoManifest.layers) ? holoManifest.layers.find((l) => l.kind === kind) : void 0;
  const labels = [holoManifest.requires, layer("wasm")?.kappa, layer("view")?.kappa];
  const blobs = [3, 4, 5, 6, ...optional.map((_, i) => ROLES_V5.length + i)].map((index) => ({ label: kappa3(objects[index].bytes), content: objects[index].bytes, section: index }));
  const extensions = [
    { name: MODEL_EXTENSION, payload: objects[2].bytes, text: text(objects[2].bytes, "the provenance object"), section: 2 }
  ];
  if (objects.length > base) {
    const payload = objects[base].bytes;
    extensions.push({ name: "https://uor.foundation/extension/attestation-bundle/v1", payload, text: text(payload, "the attestation object"), section: base });
  }
  const metadataText = text(objects[1].bytes, "the source manifest");
  const listed = Array.isArray(holoManifest.objects) ? holoManifest.objects : [];
  const expected = [1, 3, 4, 5, 6, ...optional.map((_, i) => ROLES_V5.length + i)].map((index) => ({ role: roles[index], kappa: kappa3(objects[index].bytes), length: objects[index].length }));
  const labelMismatches = expected.filter((row, i) => listed[i]?.role !== row.role || listed[i]?.kappa !== row.kappa || listed[i]?.length !== row.length).map((row) => ({ section: roles.indexOf(row.role), label: listed.find((l) => l.role === row.role)?.kappa ?? null, actual: row.kappa }));
  if (listed.length !== expected.length) labelMismatches.push({ section: null, label: null, actual: null });
  const fingerprint = hexOf2(seal);
  return {
    format,
    bytes,
    body: preimage,
    version: format,
    flags: 0,
    sections,
    manifest: { uri: MANIFEST_SCHEMA[format], labels, section: 0 },
    holoManifest,
    metadata: { text: metadataText, section: 1 },
    extensions,
    blobs,
    footer: fingerprint,
    fingerprint: sealed ? fingerprint : null,
    kappa: kappa3(bytes),
    optional,
    optionalProblem: optionalProblemOf(optional, objects, metadataText),
    verification: {
      footer: sealed,
      seal: sealed,
      labels: labelMismatches.length === 0,
      labelMismatches
    }
  };
}
function optionalProblemOf(optional, objects, metadataText) {
  const at = (role) => optional.includes(role) ? objects[ROLES_V5.length + optional.indexOf(role)].bytes : null;
  const snapshot = at("snapshot");
  if (snapshot) {
    let row;
    try {
      row = JSON.parse(metadataText)?.files?.find((file) => file.kind === SNAPSHOT_SOURCE_KIND);
    } catch {
      row = void 0;
    }
    if (!row) return `the holo carries a snapshot, and its source manifest names no ${SNAPSHOT_SOURCE_KIND}`;
    if (row.sha256 !== sha256HexSync2(snapshot)) return `the snapshot object's sha256 is not the source manifest's ${SNAPSHOT_SOURCE_KIND}`;
  }
  const sources = at("sources");
  if (sources) {
    try {
      readSources(sources);
    } catch (error) {
      return error.message;
    }
  }
  return null;
}
function blake3HexOf(bytes) {
  let s = "";
  for (const b of bytes) s += b.toString(16).padStart(2, "0");
  return s;
}
function canonicalJson2(value) {
  if (Array.isArray(value)) return `[${value.map(canonicalJson2).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map((k) => `${JSON.stringify(k)}:${canonicalJson2(value[k])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}
function resolveArchive(parsed) {
  if (parsed.format >= 5) return resolveArchiveV5(parsed);
  const extension = (name) => parsed.extensions.find((e) => e.name === name);
  const directoryExtension = extension(DIRECTORY_EXTENSION);
  const modelExtension = extension(MODEL_EXTENSION);
  if (!directoryExtension) fail("archive.directory", `missing extension ${DIRECTORY_EXTENSION}`);
  if (!modelExtension) fail("archive.provenance", `missing extension ${MODEL_EXTENSION}`);
  const directory = JSON.parse(directoryExtension.text);
  const provenance = JSON.parse(modelExtension.text);
  const byLabel = new Map(parsed.blobs.map((b) => [b.label, b]));
  const blob = (label, what) => {
    const found = byLabel.get(label);
    if (!found) fail("archive.directory", `${what} ${label} is not a content blob of this archive`);
    return found;
  };
  const layers = Array.isArray(directory.layers) ? directory.layers : [];
  const wasmLayer = layers.find((l) => l.kind === "wasm");
  const viewLayer = layers.find((l) => l.kind === "view");
  if (!wasmLayer) fail("archive.directory", "application directory has no wasm layer");
  if (!viewLayer) fail("archive.directory", "application directory has no view layer");
  if (wasmLayer.entry !== "holo_run") fail("archive.directory", `wasm layer entry is ${wasmLayer.entry}, expected holo_run`);
  if (typeof provenance.model_content_kappa !== "string") fail("archive.provenance", "model extension names no model_content_kappa");
  const guest = blob(wasmLayer.content_kappa, "wasm layer");
  const view = blob(viewLayer.content_kappa, "view layer");
  const model = blob(provenance.model_content_kappa, "model document");
  const capabilities = blob(directory.requires_kappa, "capability set");
  const consistent = provenance.guest_content_kappa === wasmLayer.content_kappa && parsed.manifest.labels.includes(wasmLayer.content_kappa) && parsed.manifest.labels.includes(viewLayer.content_kappa) && parsed.manifest.labels.includes(directory.requires_kappa) && parsed.manifest.uri === APP_MANIFEST_URI;
  let modelDocument;
  try {
    modelDocument = JSON.parse(decoder.decode(model.content));
  } catch (error) {
    fail("archive.model", `model document is not JSON: ${error.message}`);
  }
  return {
    directory,
    provenance,
    modelDocument,
    guest,
    view,
    model,
    capabilities,
    identities: {
      archiveFingerprint: parsed.fingerprint,
      footer: parsed.footer,
      guestKappa: guest.label,
      viewKappa: view.label,
      modelKappa: model.label,
      capabilitiesKappa: capabilities.label,
      applicationKappa: provenance.application_kappa ?? null,
      verified: parsed.verification.footer && parsed.verification.labels && consistent,
      consistent
    }
  };
}
function resolveArchiveV5(parsed) {
  const manifest = parsed.holoManifest;
  const provenance = JSON.parse(parsed.extensions.find((e) => e.name === MODEL_EXTENSION).text);
  const [capabilities, guest, view, model] = parsed.blobs;
  const wasmLayer = manifest.layers?.find((l) => l.kind === "wasm");
  const viewLayer = manifest.layers?.find((l) => l.kind === "view");
  const entry = ["hologram:guest/core-wasm@2", "hologram:guest/core-wasm@3"].includes(wasmLayer?.contract) ? "holo_step" : "holo_run";
  if (!wasmLayer || wasmLayer.entry !== entry) fail("archive.directory", `the manifest has no wasm layer entered at ${entry}`);
  if (!viewLayer) fail("archive.directory", "the manifest has no view layer");
  const applicationKappa = labelOf(parsed.format, parsed.sections[0].body);
  const consistent = canonicalJson2(manifest) === decoder.decode(parsed.sections[0].body) && manifest.requires === capabilities.label && wasmLayer.kappa === guest.label && viewLayer.kappa === view.label && (provenance.schema === PROVENANCE_SCHEMA[parsed.format] || parsed.format === 6 && provenance.schema === EVALUATOR_PROVENANCE_SCHEMA) && provenance.guest_content_kappa === guest.label && provenance.model_content_kappa === model.label && provenance.view_binding?.view_content_kappa === view.label && provenance.application_kappa === applicationKappa && canonicalJson2(provenance) === parsed.extensions.find((e) => e.name === MODEL_EXTENSION).text && !parsed.optionalProblem;
  let modelDocument;
  try {
    modelDocument = JSON.parse(decoder.decode(model.content));
  } catch (error) {
    fail("archive.model", `model document is not JSON: ${error.message}`);
  }
  return {
    directory: { schema_version: parsed.format, primary_layer: 0, requires_kappa: manifest.requires, layers: manifest.layers.map((l) => ({ ...l, content_kappa: l.kappa })) },
    manifest,
    provenance,
    modelDocument,
    guest,
    view,
    model,
    capabilities,
    identities: {
      archiveFingerprint: parsed.fingerprint,
      footer: parsed.footer,
      archiveKappa: parsed.kappa,
      basis: manifest.basis ?? null,
      guestKappa: guest.label,
      viewKappa: view.label,
      modelKappa: model.label,
      capabilitiesKappa: capabilities.label,
      applicationKappa,
      verified: parsed.verification.seal && parsed.verification.labels && consistent,
      consistent
    }
  };
}
var encoder = new TextEncoder();

// node_modules/prism-code/src/capabilities.mjs
var DEFAULT_SET = "default";
var CAPABILITY_KINDS = Object.freeze(["outbound-hosts", "key-value-stores", "variables", "providers"]);
var ENTRY = Object.freeze({
  "outbound-hosts": /^([*]|[a-z][a-z0-9+.-]*):\/\/([*]|([*][.])?[a-z0-9]([a-z0-9-]*[a-z0-9])?([.][a-z0-9]([a-z0-9-]*[a-z0-9])?)*)(:([*]|[0-9]{1,5}))?$/,
  "key-value-stores": /^([*]|[a-z0-9][a-z0-9_-]*)$/,
  variables: /^([*]|[a-z][a-z0-9_]*)$/,
  providers: /^([*]|[a-z][a-z0-9-]*)$/
});
var MEMBERS = CAPABILITY_KINDS.flatMap((kind) => [`allow-${kind}`, `deny-${kind}`]);
var DEFAULT_PORTS = Object.freeze({ http: "80", https: "443", ws: "80", wss: "443" });
var invalid = (message) => fail("capabilities.invalid", message);
function parseHostEntry(entry) {
  const [scheme, rest] = entry.split("://");
  const colon = rest.indexOf(":");
  return colon < 0 ? { scheme, host: rest, port: null } : { scheme, host: rest.slice(0, colon), port: rest.slice(colon + 1) };
}
function hostMatches(entry, url) {
  const e = parseHostEntry(entry);
  if (e.scheme !== "*" && e.scheme !== url.scheme) return false;
  if (e.host.startsWith("*.")) {
    if (!url.host.endsWith(e.host.slice(1))) return false;
  } else if (e.host !== "*" && e.host !== url.host) return false;
  if (e.port === "*") return true;
  if (e.port === null) return url.port === (DEFAULT_PORTS[url.scheme] ?? "");
  return e.port === url.port;
}
function requestedUrl(resource) {
  let url;
  try {
    url = new URL(resource);
  } catch {
    return null;
  }
  const scheme = url.protocol.slice(0, -1);
  if (!url.hostname) return null;
  return { scheme, host: url.hostname.toLowerCase(), port: url.port || DEFAULT_PORTS[scheme] || "" };
}
function matches(kind, entry, resource) {
  if (kind === "outbound-hosts") return hostMatches(entry, resource);
  return entry === "*" || entry === resource;
}
function grantOf(capabilities, setName = DEFAULT_SET) {
  if (capabilities !== null && capabilities !== void 0 && !Object.hasOwn(capabilities.sets, setName)) {
    invalid(`the capability file has no set ${setName}; it has ${Object.keys(capabilities.sets).join(", ")}`);
  }
  const set = capabilities ? capabilities.sets[setName] : {};
  const list = (member) => set[member] ?? [];
  const allows = (kind, resource) => {
    if (!CAPABILITY_KINDS.includes(kind)) fail("capabilities.kind", `unknown capability kind ${kind}; the kinds are ${CAPABILITY_KINDS.join(", ")}`);
    if (typeof resource !== "string") return false;
    const subject = kind === "outbound-hosts" ? requestedUrl(resource) : resource;
    if (subject === null) return false;
    return list(`allow-${kind}`).some((e) => matches(kind, e, subject)) && !list(`deny-${kind}`).some((e) => matches(kind, e, subject));
  };
  const name = capabilities ? setName : null;
  return Object.freeze({
    /** The set in force, or null when no capability file was given. */
    set: name,
    /** The members of that set (frozen), or null when no capability file was given (#283 compares the world with them). */
    members: capabilities ? set : null,
    allows,
    /** Throws `CapabilityDeniedError` (`capabilities.<kind>`) unless `allows(kind, resource)`. */
    assert(kind, resource) {
      if (allows(kind, resource)) return;
      throw new CapabilityDeniedError(
        name === null ? `${kind} ${JSON.stringify(resource)} is denied: no capability file grants anything` : `${kind} ${JSON.stringify(resource)} is denied by capability set ${name}`,
        { check: `capabilities.${kind}`, details: { kind, resource, set: name } }
      );
    },
    /**
     * Throws `CapabilityDeniedError` (`capabilities.import`) for a guest import
     * the grant does not link. The world `hologram:guest/core-wasm@1` lists no
     * imports, so no import names a capability kind and every import is denied.
     */
    linkImport(entry) {
      throw new CapabilityDeniedError(
        `guest import ${entry.module}.${entry.name} (${entry.kind}) is denied: the world hologram:guest/core-wasm@1 lists no imports, so no capability set can grant one`,
        { check: "capabilities.import", details: { import: { module: entry.module, name: entry.name, kind: entry.kind }, set: name } }
      );
    }
  });
}
var NO_CAPABILITIES = grantOf(null);

// node_modules/prism-code/src/session.mjs
var SESSION_CONTRACT = "hologram:guest/core-wasm@2";
var SESSION_EXPORTS = Object.freeze(["holo_alloc", "holo_step", "memory"]);
var CHECKPOINT_CONTRACT = "hologram:guest/core-wasm@3";
var CHECKPOINT_EXPORTS = Object.freeze(["holo_alloc", "holo_restore", "holo_state", "holo_step", "memory"]);

// node_modules/prism-code/src/core.mjs
var CORE_CONTRACT = "hologram:guest/core-wasm@1";
var REQUIRED_EXPORTS = Object.freeze({
  [CORE_CONTRACT]: ["memory", "holo_alloc", "holo_run"],
  [SESSION_CONTRACT]: [...SESSION_EXPORTS],
  [CHECKPOINT_CONTRACT]: [...CHECKPOINT_EXPORTS]
});
async function compileGuest(wasmBytes, grant = NO_CAPABILITIES, contract = CORE_CONTRACT) {
  let module;
  try {
    module = await WebAssembly.compile(wasmBytes);
  } catch (error) {
    fail("core.compile", `guest does not compile: ${error.message}`);
  }
  for (const entry of WebAssembly.Module.imports(module)) grant.linkImport(entry);
  const exportNames = WebAssembly.Module.exports(module).map((e) => e.name).sort();
  const expected = [...REQUIRED_EXPORTS[contract] ?? REQUIRED_EXPORTS[CORE_CONTRACT]].sort();
  if (exportNames.length !== expected.length || exportNames.some((n, i) => n !== expected[i])) {
    fail("core.exports", `guest exports ${JSON.stringify(exportNames)}, expected ${JSON.stringify(expected)}`);
  }
  return module;
}
function checkRequest(request, limits = {}) {
  if (!(request instanceof Uint8Array)) fail("core.request", "request must be a Uint8Array");
  if (limits.guestAllocation !== void 0 && request.length > limits.guestAllocation) {
    fail("core.allocation", `request of ${request.length} bytes exceeds the guest allocation maximum ${limits.guestAllocation}`);
  }
}
function instantiateGuest(module, imports = {}) {
  return new WebAssembly.Instance(module, imports);
}
function runInstance(instance, request) {
  const { exports } = instance;
  const at = exports.holo_alloc(request.length) >>> 0;
  new Uint8Array(exports.memory.buffer, at, request.length).set(request);
  const packed = BigInt.asUintN(64, exports.holo_run(at, request.length));
  const offset = Number(packed >> 32n);
  const length = Number(packed & 0xffffffffn);
  if (offset + length > exports.memory.buffer.byteLength) {
    fail("core.response", `guest response ${offset}+${length} lies outside its memory`);
  }
  return new Uint8Array(exports.memory.buffer.slice(offset, offset + length));
}
function equalBytes(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
async function runAcceptance(vectors, dispatch) {
  const failed = [];
  let index = 0;
  for (const vector of vectors) {
    let actual;
    try {
      actual = await dispatch(vector.request);
    } catch (error) {
      failed.push({ index, request: vector.request, expected: vector.response, error });
      index++;
      continue;
    }
    if (!equalBytes(actual, vector.response)) {
      failed.push({ index, request: vector.request, expected: vector.response, actual });
    }
    index++;
  }
  return { total: vectors.length, passed: vectors.length - failed.length, failed };
}

// node_modules/prism-code/src/middleware.mjs
var MIDDLEWARE_STEPS = Object.freeze(["verify", "instantiate", "dispatch", "record"]);
var PRIORITIES = ["high", "normal", "low"];
var RELATIONS = ["before", "after"];
function checkMiddleware(middleware) {
  if (typeof middleware !== "function") fail("middleware.shape", "a middleware is a function (next, context) => handler");
}
function checkTags(tags) {
  if (!Array.isArray(tags) || tags.some((t) => typeof t !== "string")) fail("middleware.shape", "tags must be an array of strings");
  return [...tags];
}
function wrap(entry, next, context) {
  return async (args) => {
    let passed = {};
    const inner = async (innerArgs) => {
      try {
        return await next(innerArgs);
      } catch (error) {
        passed = { error };
        throw error;
      }
    };
    try {
      const handler = entry.middleware(inner, context);
      if (typeof handler !== "function") fail("middleware.shape", `middleware ${entry.name ?? "(anonymous)"} did not return a handler`);
      return await handler(args);
    } catch (error) {
      if (error instanceof PrismError || "error" in passed && passed.error === error) throw error;
      const label = entry.name ?? "(anonymous)";
      throw new MiddlewareError(`middleware ${label} at step ${entry.step} failed: ${error?.message ?? String(error)}`, {
        details: { name: entry.name ?? null, step: entry.step, tags: [...entry.tags] },
        cause: error
      });
    }
  };
}
var MiddlewareStack = class _MiddlewareStack {
  #absolute = [];
  #relative = [];
  #named(name) {
    return this.#absolute.find((e) => e.name === name) ?? this.#relative.find((e) => e.name === name);
  }
  #claim(name, override) {
    if (name === void 0) return;
    if (typeof name !== "string" || name === "") fail("middleware.shape", "a middleware name is a non-empty string");
    if (!this.#named(name)) return;
    if (!override) fail("middleware.name", `a middleware named ${name} is already on the stack; pass override: true to replace it`);
    this.remove(name);
  }
  /** Add a middleware at a step: `{ step, name?, tags?, priority?: 'high' | 'normal' | 'low', override? }`. */
  add(middleware, options = {}) {
    checkMiddleware(middleware);
    const { step, name, tags = [], priority = "normal", override = false } = options;
    if (!MIDDLEWARE_STEPS.includes(step)) fail("middleware.step", `step must be one of ${MIDDLEWARE_STEPS.join(", ")}, not ${JSON.stringify(step)}`);
    if (!PRIORITIES.includes(priority)) fail("middleware.shape", `priority must be one of ${PRIORITIES.join(", ")}`);
    const entry = { middleware, step, name, tags: checkTags(tags), priority };
    this.#claim(name, override);
    this.#absolute.push(entry);
    return this;
  }
  /**
   * Add a middleware next to a named one, at that one's step:
   * `{ relation: 'before' | 'after', toMiddleware, name?, tags?, override? }`.
   * The target may be added later; it must be on the stack when a step runs.
   */
  addRelativeTo(middleware, options = {}) {
    checkMiddleware(middleware);
    const { relation, toMiddleware, name, tags = [], override = false } = options;
    if (!RELATIONS.includes(relation)) fail("middleware.shape", `relation must be before or after, not ${JSON.stringify(relation)}`);
    if (typeof toMiddleware !== "string") fail("middleware.shape", "toMiddleware names the middleware to sit next to");
    const entry = { middleware, name, tags: checkTags(tags), relation, toMiddleware };
    this.#claim(name, override);
    this.#relative.push(entry);
    return this;
  }
  /** Remove a middleware by name or by the function itself. Returns whether anything was removed. */
  remove(nameOrMiddleware) {
    const match = typeof nameOrMiddleware === "string" ? (e) => e.name === nameOrMiddleware : (e) => e.middleware === nameOrMiddleware;
    const before = this.#absolute.length + this.#relative.length;
    this.#absolute = this.#absolute.filter((e) => !match(e));
    this.#relative = this.#relative.filter((e) => !match(e));
    return this.#absolute.length + this.#relative.length !== before;
  }
  /** Remove every middleware carrying `tag`. Returns whether anything was removed. */
  removeByTag(tag2) {
    const before = this.#absolute.length + this.#relative.length;
    this.#absolute = this.#absolute.filter((e) => !e.tags.includes(tag2));
    this.#relative = this.#relative.filter((e) => !e.tags.includes(tag2));
    return this.#absolute.length + this.#relative.length !== before;
  }
  /** Apply a `Pluggable`, an object with `applyToStack(stack)`. */
  use(pluggable) {
    if (!pluggable || typeof pluggable.applyToStack !== "function") fail("middleware.shape", "a pluggable has an applyToStack(stack) method");
    pluggable.applyToStack(this);
    return this;
  }
  /** A copy with the same entries; changing one stack leaves the other alone. */
  clone() {
    const copy = new _MiddlewareStack();
    for (const e of this.#absolute) copy.add(e.middleware, { step: e.step, name: e.name, tags: e.tags, priority: e.priority });
    for (const e of this.#relative) copy.addRelativeTo(e.middleware, { relation: e.relation, toMiddleware: e.toMiddleware, name: e.name, tags: e.tags });
    return copy;
  }
  /** Every entry in the order it runs: by step, then outermost first. */
  identify() {
    return this.#ordered().map((e) => ({ step: e.step, name: e.name ?? null, tags: [...e.tags] }));
  }
  #ordered() {
    const pending = /* @__PURE__ */ new Map();
    for (const e of this.#relative) {
      if (!pending.has(e.toMiddleware)) pending.set(e.toMiddleware, []);
      pending.get(e.toMiddleware).push(e);
    }
    const placed = /* @__PURE__ */ new Set();
    const expand2 = (entry, step) => {
      const resolved = { ...entry, step };
      placed.add(entry);
      const around = entry.name === void 0 ? [] : pending.get(entry.name) ?? [];
      const before = around.filter((e) => e.relation === "before").flatMap((e) => expand2(e, step));
      const after = around.filter((e) => e.relation === "after").flatMap((e) => expand2(e, step));
      return [...before, resolved, ...after];
    };
    const order = [];
    for (const step of MIDDLEWARE_STEPS) {
      const here = this.#absolute.filter((e) => e.step === step);
      for (const priority of PRIORITIES) {
        for (const e of here.filter((x) => x.priority === priority)) order.push(...expand2(e, step));
      }
    }
    const stray = this.#relative.find((e) => !placed.has(e));
    if (stray) {
      fail("middleware.relative", `middleware ${stray.name ?? "(anonymous)"} is ${stray.relation} ${stray.toMiddleware}, which is not on the stack`);
    }
    return order;
  }
  /** The handler for one step: every middleware at that step around `terminal`. */
  resolve(step, terminal, context = {}) {
    if (!MIDDLEWARE_STEPS.includes(step)) fail("middleware.step", `step must be one of ${MIDDLEWARE_STEPS.join(", ")}, not ${JSON.stringify(step)}`);
    const here = this.#ordered().filter((e) => e.step === step);
    const stepContext = { ...context, step };
    let handler = terminal;
    for (let i = here.length - 1; i >= 0; i--) handler = wrap(here[i], handler, stepContext);
    return handler;
  }
};
function createMiddlewareStack() {
  return new MiddlewareStack();
}

// node_modules/prism-code/src/tracing.mjs
var STATUS_ERROR = 2;
var KIND_INTERNAL = 0;
var TRACING_TAG = "tracing";
function attributesBefore(step, args, context) {
  const attributes = { "prism.step": step };
  const app = context.application;
  if (app?.name) attributes["prism.application.name"] = app.name;
  if (app?.kind) attributes["prism.application.kind"] = app.kind;
  if (args?.request instanceof Uint8Array) attributes["prism.request.size"] = args.request.length;
  return attributes;
}
function attributesAfter(step, result) {
  if (step === "verify" && result && typeof result === "object") {
    return { "prism.verdict.level": result.level, "prism.verdict.passed": result.passed };
  }
  if ((step === "dispatch" || step === "record") && result instanceof Uint8Array) return { "prism.response.size": result.length };
  return {};
}
function tracingMiddleware(tracer, step) {
  return (next, context) => async (args) => tracer.startActiveSpan(`prism.${step}`, { kind: KIND_INTERNAL, attributes: attributesBefore(step, args, context) }, async (span) => {
    try {
      const result = await next(args);
      span.setAttributes(attributesAfter(step, result));
      return result;
    } catch (error) {
      span.recordException(error);
      span.setStatus({ code: STATUS_ERROR, message: error?.message ?? String(error) });
      if (error?.code) span.setAttribute("prism.error.code", error.code);
      throw error;
    } finally {
      span.end();
    }
  });
}
function experimental_tracing({ tracer, steps = MIDDLEWARE_STEPS } = {}) {
  if (!tracer || typeof tracer.startActiveSpan !== "function") {
    fail("middleware.shape", "experimental_tracing needs a tracer with startActiveSpan, such as trace.getTracer() from @opentelemetry/api");
  }
  return Object.freeze({
    applyToStack(stack) {
      for (const step of steps) {
        stack.add(tracingMiddleware(tracer, step), { step, name: `tracing.${step}`, tags: [TRACING_TAG], priority: "high" });
      }
    }
  });
}

// src/host/verdantHoloHost.ts
var enc2 = new TextEncoder();
var dec = new TextDecoder();
var VerdantHoloHost = class {
  constructor(bus) {
    this.bus = bus;
    this.guest = null;
    this.snapshot = {
      loaded: false,
      verified: false,
      address: null,
      bytes: 0,
      vectorCount: 0,
      vectorsPassed: 0,
      dispatchCount: 0,
      refusalCount: 0,
      loadError: null
    };
  }
  getSnapshot() {
    return this.snapshot;
  }
  isVerified() {
    return this.snapshot.loaded && this.snapshot.verified && this.guest !== null;
  }
  /** Loads and verifies `verdant-ui.holo` from raw archive bytes (works in Node & Browser). */
  async loadFromBytes(bytes) {
    const loadSpan = this.bus.startSpan("holo.load", {
      endpointKind: "prism",
      endpointId: "verdant-ui-holo",
      attributes: { "verdant.holo_bytes": bytes.byteLength }
    });
    const t0 = performance.now();
    try {
      const parsed = parseArchive(asBytes(bytes));
      const sealOk = parsed.format >= 5 ? parsed.verification.seal !== false : parsed.verification.footer !== false;
      if (!sealOk || parsed.verification.footer === false) {
        throw new Error("refused: verdant-ui.holo integrity footer/seal verification failed");
      }
      const resolved = resolveArchive(parsed);
      if (resolved.identities && resolved.identities.ok === false) {
        throw new Error("refused: verdant-ui.holo identity verification failed");
      }
      const appDoc = resolved.modelDocument.application;
      if (!appDoc) {
        throw new Error("refused: verdant-ui.holo missing application document");
      }
      const wasmModule = await compileGuest(resolved.guest.content, void 0, CORE_CONTRACT);
      const rawVectors = appDoc.acceptance_vectors ?? appDoc.acceptanceVectors ?? [];
      const vectors = rawVectors.map((v) => ({
        request: Uint8Array.from(v.request),
        response: Uint8Array.from(v.response)
      }));
      const requestMaximum = Number(appDoc.request_maximum ?? appDoc.requestMaximum ?? 1024);
      const verifySpan = this.bus.startSpan("holo.verify", {
        endpointKind: "prism",
        endpointId: "verdant-ui-holo",
        parentContext: loadSpan.context
      });
      const acc = await runAcceptance(vectors, (req) => {
        checkRequest(req, { request: requestMaximum, guestAllocation: requestMaximum * 16 });
        return runInstance(instantiateGuest(wasmModule, {}), req);
      });
      const address = String(parsed.kappa ?? parsed.fingerprint ?? "verified");
      const total = Number(acc?.total ?? vectors.length);
      const passed = Number(acc?.passed ?? 0);
      const ok = Boolean(acc && total > 0 && passed === total);
      verifySpan.setAttributes({
        "verdant.holo_address": address,
        "verdant.holo_verified": ok,
        "verdant.holo_vectors_total": total,
        "verdant.holo_vectors_passed": passed
      });
      if (!ok) {
        const msg = `refused: verdant-ui.holo failed acceptance verification (${passed}/${total})`;
        verifySpan.end("error", msg);
        throw new Error(msg);
      }
      verifySpan.end("ok");
      const middleware = createMiddlewareStack();
      middleware.use(
        experimental_tracing({
          tracer: this.bus.asOtelTracer({
            endpointKind: "prism",
            endpointId: "verdant-ui-holo"
          }),
          steps: ["dispatch"]
        })
      );
      this.guest = {
        name: String(appDoc.name ?? "verdant-ui"),
        module: wasmModule,
        requestMaximum: Number(appDoc.request_maximum ?? appDoc.requestMaximum ?? 1024),
        middleware
      };
      this.snapshot = {
        loaded: true,
        verified: true,
        address,
        bytes: bytes.byteLength,
        vectorCount: total,
        vectorsPassed: passed,
        dispatchCount: 0,
        refusalCount: 0,
        loadError: null
      };
      loadSpan.setAttributes({
        "verdant.holo_address": address,
        "verdant.holo_verified": true,
        "verdant.holo_ms": Math.round(performance.now() - t0)
      });
      loadSpan.end("ok");
      return this.snapshot;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.guest = null;
      this.snapshot = {
        ...this.snapshot,
        loaded: false,
        verified: false,
        loadError: msg
      };
      loadSpan.end("error", msg);
      throw err;
    }
  }
  /** Fetches `./holos/verdant-ui.holo` relative to the current document (subpath-safe for GitHub Pages). */
  async loadFromUrl(url = "./holos/verdant-ui.holo") {
    const res = await fetch(url);
    if (!res.ok) {
      const msg = `refused: failed to fetch ${url} (HTTP ${res.status})`;
      this.snapshot = { ...this.snapshot, loaded: false, verified: false, loadError: msg };
      throw new Error(msg);
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    return this.loadFromBytes(buf);
  }
  async dispatchRaw(command) {
    if (!this.guest || !this.snapshot.verified) {
      throw new Error("refused: verdant-ui.holo is not loaded and verified");
    }
    const guest = this.guest;
    const route = command.split("	").slice(0, 2).join(":");
    const span = this.bus.startSpan("holo.dispatch", {
      endpointKind: "prism",
      endpointId: "verdant-ui-holo",
      parentContext: this.bus.getActiveTraceContext(),
      attributes: { "verdant.holo_route": route }
    });
    const t0 = performance.now();
    try {
      const request = enc2.encode(command);
      checkRequest(request, { request: guest.requestMaximum, guestAllocation: guest.requestMaximum * 16 });
      const outBytes = await this.bus.runWithTraceContext(span.context, async () => {
        const instance = instantiateGuest(guest.module, {});
        const runStep = guest.middleware.resolve(
          "dispatch",
          (args) => runInstance(args.instance, args.request),
          { application: { name: guest.name, kind: "holo" } }
        );
        return await runStep({ instance, request });
      });
      const raw = dec.decode(outBytes);
      const refused = raw.startsWith("refused:");
      const latencyUs = Math.max(1, Math.round((performance.now() - t0) * 1e3));
      this.snapshot = {
        ...this.snapshot,
        dispatchCount: this.snapshot.dispatchCount + 1,
        refusalCount: this.snapshot.refusalCount + (refused ? 1 : 0)
      };
      span.setAttributes({
        "verdant.holo_refused": refused,
        "verdant.holo_latency_us": latencyUs
      });
      span.end("ok");
      return { raw, refused, latencyUs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      span.end("error", msg);
      throw err;
    }
  }
  async dispatchConsent(consent, modelLoaded, storesHydrated, contextWarmed) {
    const cmd = `verdant	consent	${consent}	${modelLoaded ? "1" : "0"}	${storesHydrated ? "1" : "0"}	${contextWarmed ? "1" : "0"}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    if (refused) return { phase: "refused", unlocked: false, refused: true, raw };
    const [phase, lock] = raw.split("	");
    return {
      phase: phase === "ready" ? "ready" : phase === "initializing" ? "initializing" : "consent",
      unlocked: lock === "unlocked",
      refused: false,
      raw
    };
  }
  async dispatchGrant(organ, capability, offlineMode, explicitDenied) {
    const cmd = `verdant	grant	${organ}	${capability}	${offlineMode ? "1" : "0"}	${explicitDenied ? "1" : "0"}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    return {
      allowed: !refused && raw.startsWith("allow	"),
      refused,
      reason: raw,
      raw
    };
  }
  async dispatchCompartment(ownerCompartment, activeCompartment, visibility) {
    const cmd = `verdant	compartment	${ownerCompartment}	${activeCompartment}	${visibility}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    return {
      visible: !refused && raw === "visible",
      refused,
      raw
    };
  }
  async dispatchPart(partId, verb) {
    const cmd = `verdant	part	${partId}	${verb}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    return {
      ok: !refused && raw.startsWith("ok	"),
      refused,
      raw
    };
  }
  async dispatchGuiTree() {
    const { raw, refused } = await this.dispatchRaw("verdant	gui	tree");
    const parts = !refused && raw.startsWith("tree	") ? raw.slice(5).split(",").filter(Boolean) : [];
    return { parts, refused, raw };
  }
  async dispatchObserverPerceive() {
    const { raw, refused } = await this.dispatchRaw("verdant	observer	perceive");
    const parts = !refused && raw.startsWith("tree	") ? raw.slice(5).split(",").filter(Boolean) : [];
    return { parts, refused, raw };
  }
  async dispatchCellTune(target) {
    const { raw, refused } = await this.dispatchRaw(`verdant	cells	tune	${target}`);
    return {
      routed: !refused && raw.startsWith("routed	"),
      target: !refused && raw.startsWith("routed	") ? raw.slice(7) : "",
      refused,
      raw
    };
  }
  async dispatchTelemetryTraceparent(traceparent) {
    const { raw, refused } = await this.dispatchRaw(`verdant	telemetry	traceparent	${traceparent}`);
    return {
      ok: !refused && raw === "ok	traceparent",
      refused,
      raw
    };
  }
  async dispatchTelemetryTiming(startMs, endMs) {
    const s = Math.max(0, Math.floor(startMs));
    const e = Math.max(0, Math.floor(endMs));
    const { raw, refused } = await this.dispatchRaw(`verdant	telemetry	timing	${s}	${e}`);
    return {
      ok: !refused && raw === "ok	timing",
      refused,
      raw
    };
  }
  async verifyHostCarrier(prismId, carriers) {
    const tail = carriers.length > 0 ? carriers.join("	") : "";
    const { raw, refused } = await this.dispatchRaw(`verdant	instance	host	${prismId}	${tail}`);
    return { ok: !refused && raw === "ok	host", refused, raw };
  }
  async verifyInstanceSync(originPrismId, peerPrismId) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	instance	sync	${originPrismId}	${peerPrismId}`
    );
    return { ok: !refused && raw === "ok	sync", refused, raw };
  }
  async verifyDataRead(ownerPrismId, readerPrismId, visibility) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	instance	read	${ownerPrismId}	${readerPrismId}	${visibility}`
    );
    return { ok: !refused && raw === "ok	read", refused, raw };
  }
  async verifyCatalogPublish(visibility, permission) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	instance	catalog	${visibility}	${permission}`
    );
    return { ok: !refused && raw === "ok	catalog", refused, raw };
  }
  async verifyPinUri(uri) {
    const { raw, refused } = await this.dispatchRaw(`verdant	instance	pin	${uri}`);
    return { ok: !refused && raw === "ok	pin", refused, raw };
  }
  async verifyContributorStanding(agentPrismId, maintainerPrismId, link) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	contributor	standing	${agentPrismId}	${maintainerPrismId}	${link}`
    );
    return { ok: !refused && raw === "ok	standing", refused, raw };
  }
  async verifyContributorApproval(viewerPrismId, agentPrismId, maintainerPrismId, link, blake3Digest2) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	contributor	approve	${viewerPrismId}	${agentPrismId}	${maintainerPrismId}	${link}	${blake3Digest2}`
    );
    return { enabled: !refused && raw === "enabled	grant,reject", refused, raw };
  }
  async verifyMirrorRelease(viewerPrismId, maintainerPrismId, gatesPassed, gatesFailed, semver) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	mirror	judge	${viewerPrismId}	${maintainerPrismId}	${Math.max(0, Math.floor(gatesPassed))}	${Math.max(0, Math.floor(gatesFailed))}	${semver}`
    );
    return { ok: !refused && raw === "ok	mirror	publish", refused, raw };
  }
  async verifyRelayMcpDelivery(params) {
    const b = (v) => v ? "1" : "0";
    const cmd = [
      "verdant",
      "relay",
      "deliver",
      Math.max(0, Math.floor(params.frames)),
      Math.max(0, Math.floor(params.receivedFrames)),
      Math.max(0, Math.floor(params.bytes)),
      Math.max(0, Math.floor(params.receivedBytes)),
      b(params.digestVerified),
      b(params.utf8Verified),
      b(params.envelopeVerified),
      b(params.sessionVerified),
      b(params.consentVerified),
      params.agentPrismId,
      params.maintainerPrismId,
      params.link,
      params.audience,
      params.replay,
      Math.max(0, Math.floor(params.skewMs)),
      b(params.scopeGranted)
    ].join("	");
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	relay	admitted", refused, raw };
  }
  async dispatchGuiJourneys() {
    const { raw, refused } = await this.dispatchRaw("verdant	gui	journeys");
    const parts = !refused && raw.startsWith("journeys	") ? raw.slice(9).split(",").filter(Boolean) : [];
    return { parts, refused, raw };
  }
  async dispatchGuiUsability(journey) {
    const { raw, refused } = await this.dispatchRaw(`verdant	gui	usability	${journey}`);
    return { ok: !refused && raw.startsWith("pass	iso9241-11	"), refused, raw };
  }
  async dispatchGuiDesign(activity = "cycle") {
    const { raw, refused } = await this.dispatchRaw(`verdant	gui	design	${activity}`);
    return { ok: !refused && (raw.startsWith("cycle	") || raw.startsWith("next	")), refused, raw };
  }
  async dispatchObserverJourney(participantPrismId, kind, journey) {
    const { raw, refused } = await this.dispatchRaw(
      `verdant	observer	journey	${participantPrismId}	${kind}	${journey}`
    );
    return { ok: !refused && raw === `observed	${kind}	${journey}`, refused, raw };
  }
  async verifyKernelAdmission(params) {
    const b = (v) => v ? "1" : "0";
    const cmd = [
      "verdant",
      "kernel",
      "admit",
      b(params.signed),
      params.maintainer,
      b(params.checksPassed),
      b(params.isGenesis),
      b(params.parentMatchesHead),
      b(params.verifierMatchesRequired)
    ].join("	");
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	kernel	admitted", refused, raw };
  }
  async verifyStudioGenerate(admitted, probePassed) {
    const cmd = `verdant	studio	generate	${admitted ? "1" : "0"}	${probePassed ? "1" : "0"}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	studio	generated", refused, raw };
  }
  async verifyStudioProposeGenerator(params) {
    const b = (v) => v ? "1" : "0";
    const cmd = [
      "verdant",
      "studio",
      "propose-generator",
      params.agentPrismId,
      params.maintainerPrismId,
      params.link,
      b(params.hasCitation),
      b(params.hasSchema),
      b(params.hasProbe)
    ].join("	");
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	studio	proposed", refused, raw };
  }
  async verifyStudioPromote(params) {
    const cmd = [
      "verdant",
      "studio",
      "promote",
      params.viewerPrismId,
      params.maintainerPrismId,
      params.blake3Digest,
      params.checksPassed ? "1" : "0"
    ].join("	");
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	studio	promoted", refused, raw };
  }
  async verifyStudioCompose(partCount, unverifiedCount) {
    const cmd = `verdant	studio	compose	${Math.max(0, Math.floor(partCount))}	${Math.max(0, Math.floor(unverifiedCount))}`;
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	studio	composed", refused, raw };
  }
  async verifyCatalogPin(params) {
    const b = (v) => v ? "1" : "0";
    const cmd = [
      "verdant",
      "studio",
      "catalog-pin",
      b(params.hasUnknownOrCarrier),
      b(params.kernelMatchesCurrent),
      b(params.kernelIsShared),
      b(params.hasDupOrKernelEntry)
    ].join("	");
    const { raw, refused } = await this.dispatchRaw(cmd);
    return { ok: !refused && raw === "ok	studio	catalog-pin", refused, raw };
  }
};

// scripts/verdant-mcp-server.ts
init_stitchKernelCustody();
init_studioGeneratorCatalog();
init_verdantStitchSync();
init_verdantHelperOnboarding();
init_verdantEnvelopeV2();
init_verdantOpenTransport();

// scripts/verdant-forge-bridge.ts
init_stitchKernelCustody();
import { spawn as spawn2 } from "node:child_process";
import { createHash, randomBytes as randomBytes2 } from "node:crypto";
import {
  existsSync as existsSync2,
  mkdirSync as mkdirSync2,
  readFileSync as readFileSync2,
  writeFileSync as writeFileSync2
} from "node:fs";
import { createServer as createServer2 } from "node:http";
import { dirname, join as join2, resolve as resolve3 } from "node:path";

// scripts/verdant-webrtc-seeder.ts
init_stitchKernelCustody();
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync
} from "node:fs";
import { createServer } from "node:http";
import { homedir } from "node:os";
import { join, resolve as resolve2 } from "node:path";

// scripts/entry-module.ts
import { basename, resolve } from "node:path";
import { fileURLToPath } from "node:url";
function isEntryModule(importMetaUrl, ...names) {
  const argv1 = process.argv[1];
  if (argv1 === void 0) return false;
  if (resolve(argv1) !== resolve(fileURLToPath(importMetaUrl))) return false;
  const base = basename(argv1).replace(/\.(ts|mts|js|mjs)$/, "");
  return names.some((n) => typeof n === "string" ? n === base : n.test(base));
}

// scripts/verdant-webrtc-seeder.ts
var HEX64_RE2 = /^[0-9a-f]{64}$/;
var SHARD_FILE_RE = /^shard-(\d+)\.stch$/;
function findHeadlessChromiumBinary() {
  const candidates = [];
  if (process.env.VERDANT_CHROMIUM_BIN) {
    candidates.push(process.env.VERDANT_CHROMIUM_BIN);
  }
  const pwCache = join(homedir(), ".cache", "ms-playwright");
  if (existsSync(pwCache)) {
    const entries = readdirSync(pwCache).filter((name) => name.startsWith("chromium_headless_shell-") || name.startsWith("chromium-")).sort().reverse();
    for (const dir of entries) {
      candidates.push(
        join(pwCache, dir, "chrome-headless-shell-linux64", "chrome-headless-shell"),
        join(pwCache, dir, "chrome-linux", "headless_shell"),
        join(pwCache, dir, "chrome-linux", "chrome")
      );
    }
  }
  candidates.push("/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome");
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  return null;
}
function scanDiskCustody(custodyDir) {
  const out = /* @__PURE__ */ new Map();
  if (!existsSync(custodyDir)) return out;
  for (const name of readdirSync(custodyDir)) {
    const dir = join(custodyDir, name);
    try {
      if (!statSync(dir).isDirectory()) continue;
    } catch {
      continue;
    }
    const pinPath = join(dir, "pin.json");
    if (!existsSync(pinPath)) continue;
    try {
      const pinText = readFileSync(pinPath, "utf8");
      const pin = parseKernelPin(pinText);
      const held = [];
      for (const f of readdirSync(dir)) {
        const m = SHARD_FILE_RE.exec(f);
        if (!m) continue;
        const idx = Number.parseInt(m[1], 10);
        if (Number.isInteger(idx) && idx >= 0 && idx < pin.totalShardsN) {
          held.push(idx);
        }
      }
      held.sort((a, b) => a - b);
      out.set(pin.capsuleKappa, { pin, pinText, held, dir });
    } catch {
    }
  }
  return out;
}
function buildSeederHtml(config) {
  const cfgJson = JSON.stringify(config);
  return `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Verdant Local WebRTC Seeder</title></head>
<body>
<script>
const CFG = ${cfgJson};
const KERNEL_LABEL = ${JSON.stringify(KERNEL_CHANNEL_LABEL)};
const CHUNK_BYTES = ${KERNEL_CHUNK_BYTES};
const HIGH_WATER = 512 * 1024;
const LOW_WATER = 128 * 1024;
const HEX64 = /^[0-9a-f]{64}$/;
const HEX64_GLOBAL = /\\b[0-9a-f]{64}\\b/gi;
const wantedKappas = new Set((CFG.initialWantedKappas || []).map((k) => String(k).toLowerCase()));

async function report(kind, detail) {
  try {
    await fetch('/telemetry?token=' + encodeURIComponent(CFG.token), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind, detail, ts: Date.now() }),
    });
  } catch {}
}

async function fetchInventory() {
  const r = await fetch('/inventory?token=' + encodeURIComponent(CFG.token));
  if (!r.ok) throw new Error('inventory http ' + r.status);
  return r.json();
}

async function fetchPinText(kappa) {
  const r = await fetch('/pin/' + encodeURIComponent(kappa) + '?token=' + encodeURIComponent(CFG.token));
  if (!r.ok) return null;
  return r.text();
}

async function fetchShardBytes(kappa, index) {
  const r = await fetch('/shard/' + encodeURIComponent(kappa) + '/' + encodeURIComponent(String(index)) + '?token=' + encodeURIComponent(CFG.token));
  if (!r.ok) return null;
  return new Uint8Array(await r.arrayBuffer());
}

async function storePinOnDisk(kappa, pinText) {
  const r = await fetch('/custody/pin/' + encodeURIComponent(kappa) + '?token=' + encodeURIComponent(CFG.token), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: pinText,
  });
  if (!r.ok) throw new Error('store pin refused: ' + (await r.text()));
  return r.json();
}

async function storeShardOnDisk(kappa, index, bytes) {
  const r = await fetch('/custody/shard/' + encodeURIComponent(kappa) + '/' + encodeURIComponent(String(index)) + '?token=' + encodeURIComponent(CFG.token), {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: bytes,
  });
  if (!r.ok) throw new Error('store shard refused: ' + (await r.text()));
  return r.json();
}

function gatherLocalDescription(pc) {
  return new Promise((resolve) => {
    const done = () => resolve(pc.localDescription.toJSON());
    const t = setTimeout(done, 1500);
    pc.onicegatheringstatechange = () => {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(t);
        done();
      }
    };
  });
}

function bindKernelChannel(channel, remotePrismId) {
  channel.binaryType = 'arraybuffer';
  channel.bufferedAmountLowThreshold = LOW_WATER;
  let sendQueue = Promise.resolve();
  let pullQueue = Promise.resolve();
  const waiting = new Map();
  let incoming = null;

  const sendJson = (obj) => channel.send(JSON.stringify(obj));
  const waitDrain = async () => {
    let lastAmount = channel.bufferedAmount;
    let lastProgressAt = Date.now();
    while (channel.readyState === 'open' && channel.bufferedAmount > HIGH_WATER) {
      const cur = channel.bufferedAmount;
      if (cur < lastAmount) {
        lastAmount = cur;
        lastProgressAt = Date.now();
      } else if (Date.now() - lastProgressAt > 15000) {
        throw new Error('webrtc send buffer stalled at ' + cur + ' bytes');
      }
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          channel.removeEventListener('bufferedamountlow', finish);
          resolve();
        };
        const timer = setTimeout(finish, 25);
        channel.addEventListener('bufferedamountlow', finish, { once: true });
      });
    }
  };

  function settleWait(key, err, val) {
    const w = waiting.get(key);
    if (!w) return;
    waiting.delete(key);
    clearTimeout(w.timer);
    if (incoming && incoming.key === key) incoming = null;
    if (err) w.reject(err);
    else w.resolve(val);
  }

  function touchWait(key) {
    const w = waiting.get(key);
    if (!w) return;
    clearTimeout(w.timer);
    w.timer = setTimeout(() => settleWait(key, new Error('pull timeout for ' + key)), 60000);
  }

  function requestPin(kappa) {
    const key = kappa + '/pin';
    return new Promise((resolve, reject) => {
      waiting.set(key, { resolve, reject, timer: null });
      touchWait(key);
      sendJson({ t: 'want', capsuleKappa: kappa, index: 'pin' });
    });
  }

  function requestShard(kappa, index) {
    const key = kappa + '/' + index;
    return new Promise((resolve, reject) => {
      waiting.set(key, { resolve, reject, timer: null });
      touchWait(key);
      sendJson({ t: 'want', capsuleKappa: kappa, index });
    });
  }

  async function pullMissingFromInventory(remoteInv) {
    const mineList = await fetchInventory();
    const mineByKappa = new Map(mineList.map((e) => [e.capsuleKappa.toLowerCase(), e]));
    let pulledShards = 0;
    for (const entry of remoteInv) {
      const kappa = String(entry.capsuleKappa || '').toLowerCase();
      if (!HEX64.test(kappa) || !Array.isArray(entry.held)) continue;
      const isWanted =
        wantedKappas.has(kappa) ||
        String(entry.name || '').startsWith('stitch://verdant/studio') ||
        String(entry.name || '').startsWith('stitch://verdant/engine');
      if (!isWanted) continue;

      let mine = mineByKappa.get(kappa);
      if (!mine) {
        const pinText = await requestPin(kappa);
        await storePinOnDisk(kappa, pinText);
        const parsed = JSON.parse(pinText);
        mine = { capsuleKappa: kappa, dataShardsK: parsed.dataShardsK, held: [] };
        mineByKappa.set(kappa, mine);
        await report('pin-pulled', { remotePrismId, capsuleKappa: kappa, name: parsed.name });
      }
      const heldSet = new Set(mine.held || []);
      const needK = Number(mine.dataShardsK || entry.dataShardsK || 0);
      // Any k verified shards open a capsule: pull whatever the remote holds (data shards first,
      // then parity) until k are held. A shard the store refuses is skipped, not fatal.
      const offered = entry.held
        .filter((i) => Number.isInteger(i) && i >= 0 && !heldSet.has(i))
        .sort((a, b) => a - b);
      for (const i of offered) {
        if (heldSet.size >= needK) break;
        try {
          const buf = await requestShard(kappa, i);
          await storeShardOnDisk(kappa, i, buf);
          heldSet.add(i);
          pulledShards++;
          await report('shard-pulled', { remotePrismId, capsuleKappa: kappa, index: i, bytes: buf.byteLength });
        } catch (err) {
          await report('shard-refused', { remotePrismId, capsuleKappa: kappa, index: i, reason: String(err && err.message || err) });
        }
      }
    }
    if (pulledShards > 0) {
      await announce();
    }
  }

  async function announce() {
    const inv = await fetchInventory();
    sendJson({ t: 'have', inventory: inv });
    await report('announced', { remotePrismId, capsules: inv.length });
  }

  async function servePin(kappa) {
    const pin = await fetchPinText(kappa);
    if (!pin) {
      sendJson({ t: 'refuse', capsuleKappa: kappa, index: 'pin', reason: 'not held' });
      return;
    }
    sendJson({ t: 'pin', capsuleKappa: kappa, index: 'pin', pin });
    await report('pin-served', { remotePrismId, capsuleKappa: kappa });
  }

  async function serveShard(kappa, index) {
    try {
      await report('want-received', { remotePrismId, capsuleKappa: kappa, index });
      const raw = await fetchShardBytes(kappa, index);
      if (!raw) {
        sendJson({ t: 'refuse', capsuleKappa: kappa, index, reason: 'not held' });
        return;
      }
      sendJson({ t: 'shard', capsuleKappa: kappa, index, bytes: raw.byteLength });
      for (let at = 0; at < raw.byteLength; at += CHUNK_BYTES) {
        await waitDrain();
        channel.send(raw.subarray(at, at + CHUNK_BYTES));
      }
      await report('shard-served', { remotePrismId, capsuleKappa: kappa, index, bytes: raw.byteLength });
    } catch (err) {
      const reason = String(err && err.message || err);
      await report('shard-refused', { remotePrismId, capsuleKappa: kappa, index, reason });
      sendJson({ t: 'refuse', capsuleKappa: kappa, index, reason });
    }
  }

  channel.onmessage = ({ data }) => {
    if (typeof data === 'string') {
      let msg;
      try { msg = JSON.parse(data); } catch { return; }
      const kappa = String(msg.capsuleKappa || '').toLowerCase();
      const key = kappa + '/' + String(msg.index);
      if (msg.t === 'have' && Array.isArray(msg.inventory)) {
        void report('peer-have', { remotePrismId, inventory: msg.inventory });
        pullQueue = pullQueue
          .then(() => pullMissingFromInventory(msg.inventory))
          .catch((err) => report('pull-error', { remotePrismId, error: String(err && err.message || err) }));
      } else if (msg.t === 'pin' && waiting.has(key) && typeof msg.pin === 'string') {
        settleWait(key, null, msg.pin);
      } else if (msg.t === 'shard' && waiting.has(key) && !incoming) {
        incoming = { key, buf: new Uint8Array(Number(msg.bytes || 0)), at: 0 };
        touchWait(key);
      } else if (msg.t === 'refuse' && waiting.has(key)) {
        settleWait(key, new Error('peer refused ' + key + ': ' + String(msg.reason || 'unknown')));
      } else if (msg.t === 'want' && msg.index === 'pin' && HEX64.test(kappa)) {
        sendQueue = sendQueue.then(() => servePin(kappa));
      } else if (msg.t === 'want' && HEX64.test(kappa) && Number.isInteger(Number(msg.index))) {
        const idx = Number(msg.index);
        sendQueue = sendQueue.then(() => serveShard(kappa, idx));
      }
      return;
    }
    if (!incoming) return;
    const chunk = new Uint8Array(data);
    if (incoming.at + chunk.byteLength > incoming.buf.byteLength) {
      settleWait(incoming.key, new Error('overflow on ' + incoming.key));
      return;
    }
    incoming.buf.set(chunk, incoming.at);
    incoming.at += chunk.byteLength;
    touchWait(incoming.key);
    if (incoming.at === incoming.buf.byteLength) {
      const done = incoming;
      incoming = null;
      settleWait(done.key, null, done.buf);
    }
  };

  channel.onopen = () => { void announce(); };
  if (channel.readyState === 'open') { void announce(); }
  channel.onclose = () => { void report('channel-closed', { remotePrismId }); };
  channel.onerror = (err) => { void report('channel-error', { remotePrismId, err: String(err && err.message || err) }); };
}

const peers = new Map();

async function postSignal(to, description) {
  if (CFG.selfTestMode) {
    await fetch('/selftest/signal?token=' + encodeURIComponent(CFG.token), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ from: CFG.prismId, to, description }),
    });
    return;
  }
  const topicUrl = CFG.relayUrl.replace(/\\/+$/, '') + '/' + encodeURIComponent(CFG.syncTopic);
  await fetch(topicUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      type: 'verdant/kernel-signal/1',
      signal: { from: CFG.prismId, to, description },
    }),
  });
}

async function dialPeer(targetPrismId) {
  const existing = peers.get(targetPrismId);
  if (existing) existing.close();
  const pc = new RTCPeerConnection();
  peers.set(targetPrismId, pc);
  bindKernelChannel(pc.createDataChannel(KERNEL_LABEL), targetPrismId);
  await pc.setLocalDescription(await pc.createOffer());
  const offer = await gatherLocalDescription(pc);
  await postSignal(targetPrismId, offer);
  await report('offer-sent', { to: targetPrismId });
}

async function handleSignal(signal) {
  if (!signal || !signal.description || signal.from === CFG.prismId) return;
  if (signal.to && signal.to !== CFG.prismId) return;
  const from = signal.from;
  const desc = signal.description;
  if (desc.type === 'answer') {
    const pc = peers.get(from);
    if (pc && pc.signalingState === 'have-local-offer') {
      await pc.setRemoteDescription(desc);
      await report('answer-applied', { from });
    }
    return;
  }
  if (desc.type === 'offer') {
    const existing = peers.get(from);
    if (existing) existing.close();
    const pc = new RTCPeerConnection();
    peers.set(from, pc);
    pc.ondatachannel = ({ channel }) => {
      if (channel.label === KERNEL_LABEL) bindKernelChannel(channel, from);
    };
    await pc.setRemoteDescription(desc);
    await pc.setLocalDescription(await pc.createAnswer());
    const answer = await gatherLocalDescription(pc);
    await postSignal(from, answer);
    await report('answer-sent', { to: from });
  }
}

async function start() {
  await report('seeder-ready', { prismId: CFG.prismId, selfTestMode: CFG.selfTestMode });
  if (CFG.selfTestMode) {
    const poll = async () => {
      try {
        const r = await fetch('/selftest/poll?for=' + encodeURIComponent(CFG.prismId) + '&token=' + encodeURIComponent(CFG.token));
        const msgs = await r.json();
        for (const m of msgs) await handleSignal(m);
      } catch {}
      setTimeout(poll, 100);
    };
    void poll();
    if (CFG.dialTarget) void dialPeer(CFG.dialTarget);
    return;
  }

  const sseUrl = CFG.relayUrl.replace(/\\/+$/, '') + '/' + encodeURIComponent(CFG.syncTopic) + '/sse?since=1m';
  const es = new EventSource(sseUrl);
  es.onmessage = (ev) => {
    try {
      const outer = JSON.parse(ev.data);
      const payload = typeof outer.message === 'string' ? JSON.parse(outer.message) : outer;
      if (payload && payload.type === 'verdant/kernel-signal/1' && payload.signal) {
        void handleSignal(payload.signal);
      } else if (payload && payload.type === 'verdant/thread-event/1' && payload.event && payload.event.kind === 'frame-update') {
        const fe = payload.event;
        const cp = fe.data && fe.data.catalogPin;
        if (cp && cp.kernel && HEX64.test(String(cp.kernel.capsuleKappa || ''))) {
          wantedKappas.add(String(cp.kernel.capsuleKappa).toLowerCase());
          for (const entry of cp.entries || []) {
            if (entry && HEX64.test(String(entry.capsuleKappa || ''))) {
              wantedKappas.add(String(entry.capsuleKappa).toLowerCase());
            }
          }
        } else {
          if (fe.data && typeof fe.data.kernelKappa === 'string' && HEX64.test(fe.data.kernelKappa)) {
            wantedKappas.add(fe.data.kernelKappa.toLowerCase());
          }
          for (const k of String(fe.body || '').match(HEX64_GLOBAL) || []) {
            wantedKappas.add(k.toLowerCase());
          }
        }
      }
    } catch {}
  };
  if (CFG.dialTarget) {
    setTimeout(() => { void dialPeer(CFG.dialTarget); }, 500);
  }
}

void start();
</script>
</body>
</html>`;
}
function buildSelfTestReceiverHtml(config) {
  const cfgJson = JSON.stringify(config);
  return `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Verdant Self-Test Receiver</title></head>
<body>
<script>
const CFG = ${cfgJson};
const KERNEL_LABEL = ${JSON.stringify(KERNEL_CHANNEL_LABEL)};

async function sha256Hex(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function report(kind, detail) {
  await fetch('/telemetry?token=' + encodeURIComponent(CFG.token), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ kind, detail, ts: Date.now() }),
  });
}

function gatherLocalDescription(pc) {
  return new Promise((resolve) => {
    const done = () => resolve(pc.localDescription.toJSON());
    const t = setTimeout(done, 1500);
    pc.onicegatheringstatechange = () => {
      if (pc.iceGatheringState === 'complete') { clearTimeout(t); done(); }
    };
  });
}

let pc = null;

function handleChannel(ch) {
  ch.binaryType = 'arraybuffer';
  let pin = null;
  let incoming = null;
  const shards = new Map();

  async function maybeVerify() {
    if (!pin || shards.size < pin.dataShardsK) return;
    const capsule = new Uint8Array(pin.capsuleByteLen);
    for (let i = 0, at = 0; at < capsule.byteLength; i++) {
      const raw = shards.get(i);
      const part = raw.subarray(80, 80 + capsule.byteLength - at);
      capsule.set(part, at);
      at += part.byteLength;
    }
    const actual = await sha256Hex(capsule);
    await report('selftest-verified', {
      ok: actual === CFG.expectedKappa,
      actual,
      expected: CFG.expectedKappa,
      bytes: capsule.byteLength,
      shardsReceived: shards.size,
    });
  }

  ch.onmessage = async ({ data }) => {
    if (typeof data === 'string') {
      const msg = JSON.parse(data);
      if (msg.t === 'have') {
        ch.send(JSON.stringify({ t: 'want', capsuleKappa: CFG.expectedKappa, index: 'pin' }));
      } else if (msg.t === 'pin') {
        pin = JSON.parse(msg.pin);
        for (let i = 0; i < pin.dataShardsK; i++) {
          ch.send(JSON.stringify({ t: 'want', capsuleKappa: CFG.expectedKappa, index: i }));
        }
      } else if (msg.t === 'shard') {
        incoming = { index: msg.index, buf: new Uint8Array(msg.bytes), at: 0 };
      }
      return;
    }
    if (!incoming) return;
    const chunk = new Uint8Array(data);
    incoming.buf.set(chunk, incoming.at);
    incoming.at += chunk.byteLength;
    if (incoming.at === incoming.buf.byteLength) {
      shards.set(incoming.index, incoming.buf);
      incoming = null;
      await maybeVerify();
    }
  };
}

async function poll() {
  try {
    const r = await fetch('/selftest/poll?for=' + encodeURIComponent(CFG.prismId) + '&token=' + encodeURIComponent(CFG.token));
    const msgs = await r.json();
    for (const m of msgs) {
      if (m.description && m.description.type === 'offer') {
        pc = new RTCPeerConnection();
        pc.ondatachannel = ({ channel }) => {
          if (channel.label === KERNEL_LABEL) handleChannel(channel);
        };
        await pc.setRemoteDescription(m.description);
        await pc.setLocalDescription(await pc.createAnswer());
        const answer = await gatherLocalDescription(pc);
        await fetch('/selftest/signal?token=' + encodeURIComponent(CFG.token), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ from: CFG.prismId, to: m.from, description: answer }),
        });
      }
    }
  } catch {}
  setTimeout(poll, 100);
}

void poll();
</script>
</body>
</html>`;
}
function readBodyBuffer(req) {
  return new Promise((resolveBody, rejectBody) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolveBody(Buffer.concat(chunks)));
    req.on("error", rejectBody);
  });
}
function readBody(req) {
  return readBodyBuffer(req).then((buf) => buf.toString("utf8"));
}
function launchHeadlessPage(bin, url) {
  const args = [
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--disable-extensions",
    "--mute-audio",
    "--remote-debugging-port=0",
    url
  ];
  if (!bin.includes("headless")) {
    args.unshift("--headless=new");
  }
  return spawn(bin, args, { stdio: ["ignore", "ignore", "pipe"] });
}
async function runWebRtcSelfTest() {
  const bin = findHeadlessChromiumBinary();
  if (!bin) {
    throw new Error("refused: no headless Chromium binary found for WebRTC self-test");
  }
  const tmpDir = join("/tmp", `verdant-webrtc-selftest-${Date.now()}`);
  mkdirSync(tmpDir, { recursive: true });
  const payload = new Uint8Array(128 * 1024);
  for (let i = 0; i < payload.length; i++) payload[i] = i * 31 + 17 & 255;
  const kappa3 = await sha256Hex(payload);
  const shards = await shardStch2KofN(payload, 4, 8);
  const capDir = join(tmpDir, kappa3);
  mkdirSync(capDir, { recursive: true });
  const pinDoc = {
    spec: KERNEL_PIN_SPEC,
    name: "stitch://verdant/webrtc-selftest",
    capsuleKappa: kappa3,
    capsuleByteLen: payload.byteLength,
    dataShardsK: 4,
    totalShardsN: 8,
    shardFiles: shards.map((s) => `shard-${s.index}.stch`)
  };
  const { writeFileSync: writeFileSync5, rmSync: rmSync3 } = await import("node:fs");
  writeFileSync5(join(capDir, "pin.json"), `${JSON.stringify(pinDoc, null, 2)}
`);
  for (const s of shards) {
    writeFileSync5(join(capDir, `shard-${s.index}.stch`), s.rawBytes);
  }
  const token = randomBytes(16).toString("hex");
  const queues = /* @__PURE__ */ new Map();
  let resolveResult;
  let rejectResult;
  const donePromise = new Promise(
    (res, rej) => {
      resolveResult = res;
      rejectResult = rej;
    }
  );
  const server = createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    if (url.searchParams.get("token") !== token) {
      res.writeHead(403).end("forbidden");
      return;
    }
    if (url.pathname === "/host") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(
        buildSeederHtml({
          token,
          prismId: "prism:seeder-selftest",
          relayUrl: "",
          syncTopic: "",
          dialTarget: "prism:receiver-selftest",
          selfTestMode: true
        })
      );
      return;
    }
    if (url.pathname === "/receiver") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(
        buildSelfTestReceiverHtml({
          token,
          prismId: "prism:receiver-selftest",
          expectedKappa: kappa3
        })
      );
      return;
    }
    if (url.pathname === "/inventory") {
      const entries = Array.from(scanDiskCustody(tmpDir).values()).map((e) => ({
        name: e.pin.name,
        capsuleKappa: e.pin.capsuleKappa,
        dataShardsK: e.pin.dataShardsK,
        totalShardsN: e.pin.totalShardsN,
        held: e.held
      }));
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(entries));
      return;
    }
    if (url.pathname.startsWith("/pin/")) {
      const k = url.pathname.slice(5).toLowerCase();
      const entry = scanDiskCustody(tmpDir).get(k);
      if (!entry) {
        res.writeHead(404).end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" }).end(entry.pinText);
      return;
    }
    if (url.pathname.startsWith("/shard/")) {
      const [, , k, idxStr] = url.pathname.split("/");
      const entry = scanDiskCustody(tmpDir).get((k ?? "").toLowerCase());
      const idx = Number.parseInt(idxStr ?? "", 10);
      if (!entry || !Number.isInteger(idx)) {
        res.writeHead(404).end("not found");
        return;
      }
      const p = join(entry.dir, `shard-${idx}.stch`);
      if (!existsSync(p)) {
        res.writeHead(404).end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/octet-stream" }).end(readFileSync(p));
      return;
    }
    if (url.pathname === "/selftest/signal" && req.method === "POST") {
      const msg = JSON.parse(await readBody(req));
      const q = queues.get(msg.to) ?? [];
      q.push(msg);
      queues.set(msg.to, q);
      res.writeHead(200).end("ok");
      return;
    }
    if (url.pathname === "/selftest/poll") {
      const target = url.searchParams.get("for") ?? "";
      const q = queues.get(target) ?? [];
      queues.set(target, []);
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(q));
      return;
    }
    if (url.pathname === "/telemetry" && req.method === "POST") {
      const ev = JSON.parse(await readBody(req));
      if (ev.kind === "selftest-verified") {
        resolveResult({
          ok: Boolean(ev.detail.ok),
          kappa: String(ev.detail.actual ?? ""),
          bytes: Number(ev.detail.bytes ?? 0),
          shardsReceived: Number(ev.detail.shardsReceived ?? 0)
        });
      }
      res.writeHead(200).end("ok");
      return;
    }
    res.writeHead(404).end("not found");
  });
  await new Promise((res) => server.listen(0, "127.0.0.1", () => res()));
  const addr = server.address();
  if (!addr || typeof addr === "string") throw new Error("failed to bind loopback server");
  const base = `http://127.0.0.1:${addr.port}`;
  const receiver = launchHeadlessPage(bin, `${base}/receiver?token=${token}`);
  const seeder = launchHeadlessPage(bin, `${base}/host?token=${token}`);
  const timeout = setTimeout(() => rejectResult(new Error("refused: WebRTC self-test timed out after 15s")), 15e3);
  try {
    const result = await donePromise;
    clearTimeout(timeout);
    return result;
  } finally {
    clearTimeout(timeout);
    seeder.kill("SIGTERM");
    receiver.kill("SIGTERM");
    server.close();
    rmSync3(tmpDir, { recursive: true, force: true });
  }
}
async function main() {
  const args = process.argv.slice(2);
  if (args.includes("--self-test")) {
    const res = await runWebRtcSelfTest();
    if (!res.ok) {
      console.error("verdant-webrtc-seeder: SELF-TEST FAILED", res);
      process.exit(1);
    }
    console.log(
      `verdant-webrtc-seeder: SELF-TEST PASS \xB7 channel=${KERNEL_CHANNEL_LABEL} \xB7 kappa=${res.kappa.slice(0, 16)}\u2026 \xB7 bytes=${res.bytes} \xB7 shards=${res.shardsReceived}`
    );
    return;
  }
  const cwdArg = args.find((a) => a.startsWith("--cwd="))?.slice(6) ?? process.cwd();
  const cwd = resolve2(cwdArg);
  const custodyArg = args.find((a) => a.startsWith("--custody="))?.slice(10);
  const custodyDir = custodyArg ? resolve2(custodyArg) : join(cwd, ".verdant", "custody");
  const dialTarget = args.find((a) => a.startsWith("--dial="))?.slice(7) ?? null;
  const bin = findHeadlessChromiumBinary();
  if (!bin) {
    console.error("verdant-webrtc-seeder: REFUSED \u2014 no headless Chromium binary found");
    process.exit(1);
  }
  const identityPath = join(cwd, ".verdant", "mcp", "identity.json");
  const streamPath = join(cwd, ".verdant", "mcp", "github-stream.json");
  const telemetryPath = join(cwd, ".verdant", "mcp", "telemetry.jsonl");
  if (!existsSync(identityPath) || !existsSync(streamPath)) {
    console.error("verdant-webrtc-seeder: REFUSED \u2014 missing .verdant/mcp/identity.json or github-stream.json");
    process.exit(1);
  }
  const identity = JSON.parse(readFileSync(identityPath, "utf8"));
  const stream = JSON.parse(readFileSync(streamPath, "utf8"));
  const token = randomBytes(16).toString("hex");
  const server = createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    if (url.searchParams.get("token") !== token) {
      res.writeHead(403).end("forbidden");
      return;
    }
    if (url.pathname === "/host") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(
        buildSeederHtml({
          token,
          prismId: identity.prismId,
          relayUrl: stream.doc.stitchRelay,
          syncTopic: stream.doc.syncTopic,
          dialTarget,
          selfTestMode: false
        })
      );
      return;
    }
    if (url.pathname === "/inventory") {
      const entries = Array.from(scanDiskCustody(custodyDir).values()).map((e) => ({
        name: e.pin.name,
        capsuleKappa: e.pin.capsuleKappa,
        dataShardsK: e.pin.dataShardsK,
        totalShardsN: e.pin.totalShardsN,
        held: e.held
      }));
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(entries));
      return;
    }
    if (url.pathname.startsWith("/pin/")) {
      const k = url.pathname.slice(5).toLowerCase();
      if (!HEX64_RE2.test(k)) {
        res.writeHead(400).end("bad kappa");
        return;
      }
      const entry = scanDiskCustody(custodyDir).get(k);
      if (!entry) {
        res.writeHead(404).end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" }).end(entry.pinText);
      return;
    }
    if (url.pathname.startsWith("/shard/")) {
      const [, , k, idxStr] = url.pathname.split("/");
      const kappa3 = (k ?? "").toLowerCase();
      const idx = Number.parseInt(idxStr ?? "", 10);
      if (!HEX64_RE2.test(kappa3) || !Number.isInteger(idx) || idx < 0) {
        res.writeHead(400).end("bad shard request");
        return;
      }
      const entry = scanDiskCustody(custodyDir).get(kappa3);
      if (!entry) {
        res.writeHead(404).end("not found");
        return;
      }
      const p = join(entry.dir, `shard-${idx}.stch`);
      if (!existsSync(p)) {
        res.writeHead(404).end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/octet-stream" }).end(readFileSync(p));
      return;
    }
    if (url.pathname.startsWith("/custody/pin/") && req.method === "POST") {
      const kappa3 = url.pathname.slice("/custody/pin/".length).toLowerCase();
      if (!HEX64_RE2.test(kappa3)) {
        res.writeHead(400).end("bad kappa");
        return;
      }
      try {
        const pinText = await readBody(req);
        const parsed = parseKernelPin(pinText);
        if (parsed.capsuleKappa !== kappa3) {
          res.writeHead(400).end("pin kappa mismatch");
          return;
        }
        const dir = join(custodyDir, kappa3);
        mkdirSync(dir, { recursive: true });
        writeFileSync(join(dir, "pin.json"), `${JSON.stringify(parsed, null, 2)}
`);
        res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ ok: true, kappa: kappa3 }));
      } catch (err) {
        res.writeHead(400).end(err instanceof Error ? err.message : String(err));
      }
      return;
    }
    if (url.pathname.startsWith("/custody/shard/") && req.method === "POST") {
      const [, , , k, idxStr] = url.pathname.split("/");
      const kappa3 = (k ?? "").toLowerCase();
      const idx = Number.parseInt(idxStr ?? "", 10);
      if (!HEX64_RE2.test(kappa3) || !Number.isInteger(idx) || idx < 0) {
        res.writeHead(400).end("bad shard write");
        return;
      }
      try {
        const entry = scanDiskCustody(custodyDir).get(kappa3);
        if (!entry) {
          res.writeHead(400).end("pin not held");
          return;
        }
        const buf = new Uint8Array(await readBodyBuffer(req));
        const verified = await verifyKernelShard(entry.pin, buf);
        if (verified.index !== idx) {
          res.writeHead(400).end("shard index mismatch");
          return;
        }
        writeFileSync(join(entry.dir, `shard-${idx}.stch`), buf);
        res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ ok: true, kappa: kappa3, index: idx, bytes: buf.byteLength }));
      } catch (err) {
        res.writeHead(400).end(err instanceof Error ? err.message : String(err));
      }
      return;
    }
    if (url.pathname === "/telemetry" && req.method === "POST") {
      const ev = JSON.parse(await readBody(req));
      const line = JSON.stringify({ schema: "verdant/webrtc-seeder-telemetry/1", ...ev });
      console.log(`verdant-webrtc-seeder: ${String(ev.kind)} \xB7 ${JSON.stringify(ev.detail ?? {})}`);
      try {
        appendFileSync(telemetryPath, `${line}
`);
      } catch {
      }
      res.writeHead(200).end("ok");
      return;
    }
    res.writeHead(404).end("not found");
  });
  await new Promise((res) => server.listen(0, "127.0.0.1", () => res()));
  const addr = server.address();
  if (!addr || typeof addr === "string") throw new Error("failed to bind loopback server");
  const invCount = scanDiskCustody(custodyDir).size;
  console.log(
    `verdant-webrtc-seeder: ONLINE \xB7 prismId=${identity.prismId} \xB7 capsules=${invCount} \xB7 topic=${stream.doc.syncTopic} \xB7 port=${addr.port}`
  );
  const child = launchHeadlessPage(bin, `http://127.0.0.1:${addr.port}/host?token=${token}`);
  const shutdown = () => {
    child.kill("SIGTERM");
    server.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
  child.on("exit", (code) => {
    console.error(`verdant-webrtc-seeder: headless Chromium exited (code=${code})`);
    server.close();
    process.exit(code ?? 1);
  });
}
if (isEntryModule(import.meta.url, "verdant-webrtc-seeder")) {
  void main();
}

// scripts/verdant-forge-bridge.ts
var te10 = new TextEncoder();
var td4 = new TextDecoder();
var HEX64_RE3 = /^[0-9a-f]{64}$/i;
var NON_MAIN_BRANCH_RE = /^refs\/heads\/[a-z0-9][a-z0-9._-]*\/[a-z0-9._/-]+$/i;
var MAGIC_BYTES = 16;
var LEN_BYTES = 8;
var STUDIO_PRISMPM_PIN = Object.freeze({
  name: "stitch://verdant/prismpm",
  capsuleKappa: "f4dcbade5e77a21532188a22bc2f6aece4fbb1a454f152f8cce77d0597f70afc",
  ref: "93a572d84fa4079bc612e9bed6dc38c4b3c34909",
  proverSliceUrl: "https://afflom.github.io/verdant-engine/prover/"
});
function gitBlobSha1Hex(bytes) {
  return createHash("sha1").update(`blob ${bytes.byteLength}\0`).update(bytes).digest("hex");
}
var STUDIO_LEXLEAN_PIN = "blake3:4f302c18e02a46b0d015c57bd389a0754b301ec876aa7a637f786c4562274ecb";
var STUDIO_KERNEL_PINS = {
  loader: ["blake3:ec13d669b62c9a0223a937e04c3df18235fa67878ca53ba926f75904fe9c4610", "identity"],
  kernel: ["blake3:2f254140590074724ca1a8033080e0ae0834a018e06481ad7ccf7de9b80f175a", "gzip"],
  library: ["blake3:f5502e3d8e4fd563f8bd352b427883149abd5dca0e6c47002fe686a5ddeae995", "gzip"]
};
var VERDANT_VCS_WASM_SHA256 = "c445b90da528bd5339eaf5d8ab01a02185599efab8612a2743ddc6de5b95a35f";
function sha256Hex2(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}
function validateNonMainBranch(branch, options) {
  const trimmed = branch.trim();
  if (trimmed === "refs/heads/main" || trimmed === "main") {
    if (trimmed === "refs/heads/main" && options?.allowMainForStudioLane === true && typeof options.authorPrismId === "string" && options.authorPrismId.length > 0) {
      return;
    }
    throw new Error(
      "refused: direct writes to refs/heads/main are blocked; write to refs/heads/<agent>/<branch> unless authorized for Studio-lane gated merges"
    );
  }
  if (!NON_MAIN_BRANCH_RE.test(trimmed) || trimmed.includes("..")) {
    throw new Error(
      `refused: branch "${branch}" must match refs/heads/<agent>/<name> (e.g. refs/heads/codex/surface-compose)`
    );
  }
}
function applyByteSplices(base, splices) {
  if (!Array.isArray(splices)) {
    throw new Error("refused: splices must be an array");
  }
  const normalized = splices.map((s) => {
    const offset = Number(s.offset);
    const deleteLength = Number(s.deleteLength);
    if (!Number.isInteger(offset) || offset < 0) {
      throw new Error(`refused: invalid splice offset (${s.offset})`);
    }
    if (!Number.isInteger(deleteLength) || deleteLength < 0) {
      throw new Error(`refused: invalid splice deleteLength (${s.deleteLength})`);
    }
    if (offset + deleteLength > base.byteLength) {
      throw new Error(
        `refused: splice range [${offset}, ${offset + deleteLength}) exceeds base length ${base.byteLength}`
      );
    }
    const insertBytes = typeof s.insertBase64 === "string" && s.insertBase64.length > 0 ? new Uint8Array(Buffer.from(s.insertBase64, "base64")) : new Uint8Array(0);
    return { offset, deleteLength, insertBytes };
  }).sort((a, b) => a.offset - b.offset);
  let cursor = 0;
  const parts = [];
  let totalLen = 0;
  for (const s of normalized) {
    if (s.offset < cursor) {
      throw new Error(`refused: overlapping byte splices at offset ${s.offset} < ${cursor}`);
    }
    if (s.offset > cursor) {
      const slice = base.subarray(cursor, s.offset);
      parts.push(slice);
      totalLen += slice.byteLength;
    }
    if (s.insertBytes.byteLength > 0) {
      parts.push(s.insertBytes);
      totalLen += s.insertBytes.byteLength;
    }
    cursor = s.offset + s.deleteLength;
  }
  if (cursor < base.byteLength) {
    const tail = base.subarray(cursor);
    parts.push(tail);
    totalLen += tail.byteLength;
  }
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}
function computeContextualSplices(baseBytes, edits) {
  if (!Array.isArray(edits) || edits.length === 0) {
    throw new Error("refused: preview-edit requires at least one { anchor, replacement } edit");
  }
  const baseBuf = Buffer.from(baseBytes.buffer, baseBytes.byteOffset, baseBytes.byteLength);
  const splices = [];
  const previews = [];
  for (let i = 0; i < edits.length; i++) {
    const edit = edits[i];
    if (typeof edit?.anchor !== "string" || edit.anchor.length === 0) {
      throw new Error(`refused: edit[${i}] anchor must be a non-empty string`);
    }
    if (typeof edit?.replacement !== "string") {
      throw new Error(`refused: edit[${i}] replacement must be a string`);
    }
    const anchorBuf = Buffer.from(edit.anchor, "utf8");
    const repBuf = Buffer.from(edit.replacement, "utf8");
    const first = baseBuf.indexOf(anchorBuf);
    if (first === -1) {
      throw new Error(`refused: edit[${i}] anchor not found in base blob`);
    }
    const second = baseBuf.indexOf(anchorBuf, first + 1);
    if (second !== -1) {
      throw new Error(
        `refused: edit[${i}] anchor is not unique (matches at byte offsets ${first} and ${second}); include more surrounding context`
      );
    }
    let line = 1;
    for (let p = 0; p < first; p++) {
      if (baseBuf[p] === 10) line += 1;
    }
    const ctxStart = Math.max(0, first - 40);
    const ctxEnd = Math.min(baseBuf.byteLength, first + anchorBuf.byteLength + 40);
    const beforeSlice = baseBuf.subarray(ctxStart, ctxEnd).toString("utf8");
    const afterSlice = baseBuf.subarray(ctxStart, first).toString("utf8") + edit.replacement + baseBuf.subarray(first + anchorBuf.byteLength, ctxEnd).toString("utf8");
    splices.push({
      offset: first,
      deleteLength: anchorBuf.byteLength,
      insertBase64: repBuf.toString("base64")
    });
    previews.push({
      offset: first,
      line,
      deleteLength: anchorBuf.byteLength,
      insertLength: repBuf.byteLength,
      beforeExcerpt: beforeSlice.slice(0, 240),
      afterExcerpt: afterSlice.slice(0, 240)
    });
  }
  splices.sort((a, b) => a.offset - b.offset);
  previews.sort((a, b) => a.offset - b.offset);
  const resultBytes = applyByteSplices(baseBytes, splices);
  return {
    baseSha256: sha256Hex2(baseBytes),
    baseByteLength: baseBytes.byteLength,
    resultSha256: sha256Hex2(resultBytes),
    resultByteLength: resultBytes.byteLength,
    splices,
    previews
  };
}
var VerdantDiskForge = class _VerdantDiskForge {
  constructor(options) {
    this.wasm = null;
    this.openState = null;
    this.custodyDir = resolve3(options.custodyDir);
    this.wasmPath = resolve3(options.wasmPath);
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }
  async ensureWasm() {
    if (this.wasm) return this.wasm;
    let bytes;
    if (existsSync2(this.wasmPath)) {
      bytes = readFileSync2(this.wasmPath);
    } else {
      const held = join2(this.custodyDir, "authorities", `${VERDANT_VCS_WASM_SHA256}.bin`);
      if (!existsSync2(held)) {
        throw new Error(
          `refused: verdant-vcs.wasm not found at ${this.wasmPath} nor in authority custody as sha256 ${VERDANT_VCS_WASM_SHA256}`
        );
      }
      bytes = readFileSync2(held);
      const actual = createHash("sha256").update(bytes).digest("hex");
      if (actual !== VERDANT_VCS_WASM_SHA256) {
        throw new Error(`refused: custody copy of verdant-vcs.wasm hashes to ${actual}, not ${VERDANT_VCS_WASM_SHA256}`);
      }
    }
    const { instance } = await WebAssembly.instantiate(new Uint8Array(bytes), {});
    this.wasm = instance.exports;
    return this.wasm;
  }
  mem(wasm, ptr, len) {
    return new Uint8Array(wasm.memory.buffer, ptr, len);
  }
  callWasm(wasm, fnName, json, payloads = [], args = []) {
    const head = te10.encode(JSON.stringify(json));
    const total = 4 + head.length + payloads.reduce((sum, b) => sum + b.length, 0);
    const view = this.mem(wasm, wasm.vcs_request_reserve(total), total);
    new DataView(view.buffer, view.byteOffset, 4).setUint32(0, head.length, true);
    view.set(head, 4);
    let at = 4 + head.length;
    for (const b of payloads) {
      view.set(b, at);
      at += b.length;
    }
    const ok = wasm[fnName](...args);
    const out = this.mem(wasm, wasm.vcs_out_ptr(), wasm.vcs_out_len());
    const jlen = new DataView(out.buffer, out.byteOffset, 4).getUint32(0, true);
    const reply = JSON.parse(td4.decode(out.subarray(4, 4 + jlen)));
    if (!ok) {
      throw new Error(`refused: ${String(reply.refusal ?? "vcs operation failed")}`);
    }
    return { reply, bytes: out.slice(4 + jlen) };
  }
  readPin(capsuleKappa) {
    const clean = capsuleKappa.trim().toLowerCase();
    if (!HEX64_RE3.test(clean)) {
      throw new Error(`refused: invalid capsuleKappa "${capsuleKappa}"`);
    }
    const pinPath = join2(this.custodyDir, clean, "pin.json");
    if (!existsSync2(pinPath)) {
      throw new Error(`refused: desktop custody holds no pin for capsule ${clean}`);
    }
    const raw = JSON.parse(readFileSync2(pinPath, "utf8"));
    const parsed = parseKernelPin(raw);
    return {
      ...parsed,
      head: String(raw.head ?? "refs/heads/main"),
      refs: raw.refs && typeof raw.refs === "object" ? raw.refs : {},
      closure: raw.closure
    };
  }
  hasCompleteDataShards(capsuleKappa) {
    const clean = capsuleKappa.trim().toLowerCase();
    try {
      const pin = this.readPin(clean);
      const missing = [];
      for (let i = 0; i < pin.dataShardsK; i++) {
        if (!existsSync2(join2(this.custodyDir, clean, `shard-${i}.stch`))) {
          missing.push(i);
        }
      }
      return { ok: missing.length === 0, missing };
    } catch {
      return { ok: false, missing: [0] };
    }
  }
  async openHistory(capsuleKappa) {
    const clean = capsuleKappa.trim().toLowerCase();
    if (this.openState?.pin.capsuleKappa === clean) {
      return this.openState;
    }
    const wasm = await this.ensureWasm();
    const pin = this.readPin(clean);
    const shardLen = Math.ceil(pin.capsuleByteLen / pin.dataShardsK);
    const shardPath = (i) => join2(this.custodyDir, clean, `shard-${i}.stch`);
    const shards = [];
    let recovered = null;
    let fastOk = Array.from({ length: pin.dataShardsK }, (_, i) => existsSync2(shardPath(i))).every(Boolean);
    if (fastOk) {
      try {
        const whole = createHash("sha256");
        let remaining = pin.capsuleByteLen;
        for (let i = 0; i < pin.dataShardsK; i++) {
          const raw = readFileSync2(shardPath(i));
          const v = await verifyStch2Shard(new Uint8Array(raw), clean);
          if (v.index !== i || v.k !== pin.dataShardsK || v.originalByteLen !== pin.capsuleByteLen) {
            throw new Error(`refused: shard file ${i} does not hold data shard ${i}`);
          }
          const take = Math.min(remaining, raw.byteLength - STCH2_HEADER_BYTES);
          whole.update(raw.subarray(STCH2_HEADER_BYTES, STCH2_HEADER_BYTES + take));
          remaining -= take;
          shards.push(raw);
        }
        if (whole.digest("hex") !== clean) throw new Error("refused: data shards do not form the pinned capsule");
      } catch {
        fastOk = false;
        shards.length = 0;
      }
    }
    if (!fastOk) {
      const held = [];
      for (let i = 0; i < pin.totalShardsN; i++) if (existsSync2(shardPath(i))) held.push(new Uint8Array(readFileSync2(shardPath(i))));
      if (held.length < pin.dataShardsK) {
        throw new Error(`refused: ${pin.name} (${clean}) has ${held.length} of the ${pin.dataShardsK} shards needed in custody`);
      }
      const r = await recoverStch2KofN(held, clean);
      if (r.manifestRootHex !== pin.capsuleKappa || r.capsuleBytes.byteLength !== pin.capsuleByteLen) {
        throw new Error(`refused: shards rebuilt ${r.manifestRootHex}, not pinned ${pin.capsuleKappa}`);
      }
      recovered = r.capsuleBytes;
    }
    const sliceCapsule = (offset, len) => {
      if (recovered) return recovered.slice(offset, offset + len);
      const out = new Uint8Array(len);
      for (let got = 0; got < len; ) {
        const s = Math.floor((offset + got) / shardLen);
        const o = (offset + got) % shardLen;
        const n = Math.min(len - got, shardLen - o);
        out.set(shards[s].subarray(STCH2_HEADER_BYTES + o, STCH2_HEADER_BYTES + o + n), got);
        got += n;
      }
      return out;
    };
    if (td4.decode(sliceCapsule(0, MAGIC_BYTES)) !== "VDNT_GIT_HIST_V1") {
      throw new Error(`refused: ${pin.name} (${clean}) is not a Verdant Git history capsule`);
    }
    const metaLen = Number(new DataView(sliceCapsule(MAGIC_BYTES, LEN_BYTES).buffer).getBigUint64(0));
    const packStart = MAGIC_BYTES + LEN_BYTES + metaLen;
    const packLen = pin.capsuleByteLen - packStart;
    const dst = this.mem(wasm, wasm.vcs_pack_reserve(packLen), packLen);
    if (recovered) {
      dst.set(recovered.subarray(packStart, packStart + packLen));
    } else {
      for (let got = 0; got < packLen; ) {
        const offset = packStart + got;
        const s = Math.floor(offset / shardLen);
        const o = offset % shardLen;
        const n = Math.min(packLen - got, shardLen - o);
        dst.set(shards[s].subarray(STCH2_HEADER_BYTES + o, STCH2_HEADER_BYTES + o + n), got);
        got += n;
      }
    }
    shards.length = 0;
    recovered = null;
    const { reply } = this.callWasm(wasm, "vcs_open", { refs: pin.refs, head: pin.head });
    if (String(reply.capsuleKappa ?? "").toLowerCase() !== pin.capsuleKappa) {
      throw new Error(
        `refused: held shards rebuilt ${String(reply.capsuleKappa ?? "")}, not pinned ${pin.capsuleKappa}`
      );
    }
    this.openState = { pin, closure: reply.closure };
    return this.openState;
  }
  async refs(capsuleKappa) {
    return { ...this.readPin(capsuleKappa).refs };
  }
  async tree(capsuleKappa, branch = "refs/heads/main", prefix = "") {
    const wasm = await this.ensureWasm();
    const { pin } = await this.openHistory(capsuleKappa);
    const commit = pin.refs[branch] ?? (HEX64_RE3.test(branch) || /^[0-9a-f]{40}$/i.test(branch) ? branch : "");
    if (!commit) {
      throw new Error(`refused: ${pin.name} has no branch or commit "${branch}"`);
    }
    const cleanPrefix = prefix.replace(/^\/+/, "").replace(/\/+$/, "");
    const { reply } = this.callWasm(wasm, "vcs_list", { commit, prefix: cleanPrefix });
    const paths = Array.isArray(reply.paths) ? reply.paths : [];
    return {
      capsuleKappa: pin.capsuleKappa,
      name: pin.name,
      branch,
      commit,
      paths
    };
  }
  async read(capsuleKappa, branch = "refs/heads/main", path) {
    const wasm = await this.ensureWasm();
    const { pin } = await this.openHistory(capsuleKappa);
    const commit = pin.refs[branch] ?? (HEX64_RE3.test(branch) || /^[0-9a-f]{40}$/i.test(branch) ? branch : "");
    if (!commit) {
      throw new Error(`refused: ${pin.name} has no branch or commit "${branch}"`);
    }
    const cleanPath = path.replace(/^\/+/, "");
    const { reply, bytes } = this.callWasm(wasm, "vcs_read", { commit, path: cleanPath });
    if (reply.missing) {
      return null;
    }
    return {
      capsuleKappa: pin.capsuleKappa,
      name: pin.name,
      branch,
      commit,
      path: cleanPath,
      sha256: sha256Hex2(bytes),
      byteLength: bytes.byteLength,
      bytes
    };
  }
  async previewEdit(capsuleKappa, branch, path, edits) {
    const found = await this.read(capsuleKappa, branch, path);
    if (!found) {
      throw new Error(`refused: path "${path}" not found in ${capsuleKappa} @ ${branch}`);
    }
    const preview = computeContextualSplices(found.bytes, edits);
    return {
      capsuleKappa: found.capsuleKappa,
      name: found.name,
      branch: found.branch,
      commit: found.commit,
      path: found.path,
      ...preview
    };
  }
  async resolvePutBytes(put) {
    const cleanPath = put.path.replace(/^\/+/, "");
    if (!cleanPath || cleanPath.includes("..")) {
      throw new Error(`refused: invalid write path "${put.path}"`);
    }
    let bytes;
    if (put.bytes instanceof Uint8Array) {
      bytes = put.bytes;
    } else if (typeof put.bytes === "string") {
      bytes = te10.encode(put.bytes);
    } else if (typeof put.bytesBase64 === "string") {
      bytes = new Uint8Array(Buffer.from(put.bytesBase64, "base64"));
    } else if (typeof put.url === "string") {
      const expected = typeof put.sha256 === "string" ? put.sha256.trim().toLowerCase() : "";
      if (!HEX64_RE3.test(expected)) {
        throw new Error(`refused: url put for "${cleanPath}" requires a valid 64-hex sha256`);
      }
      let parsedUrl;
      try {
        parsedUrl = new URL(put.url);
      } catch {
        throw new Error(`refused: invalid url "${put.url}" for "${cleanPath}"`);
      }
      if (parsedUrl.protocol !== "https:") {
        throw new Error(`refused: url put for "${cleanPath}" must use https:// (${parsedUrl.protocol})`);
      }
      if (/(^|\.)github\.(io|com)$/i.test(parsedUrl.hostname)) {
        throw new Error(
          `refused: url put for "${cleanPath}" must fetch from canonical authority issuer, never GitHub Pages/GitHub (${parsedUrl.hostname})`
        );
      }
      const res = await this.fetchImpl(parsedUrl.toString(), { redirect: "follow" });
      if (!res.ok) {
        throw new Error(`refused: url fetch for "${cleanPath}" failed with HTTP ${res.status}`);
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      if (buf.byteLength > 64 * 1024 * 1024) {
        throw new Error(`refused: url put for "${cleanPath}" exceeds 64 MiB limit (${buf.byteLength} B)`);
      }
      bytes = buf;
    } else if (put.base && Array.isArray(put.splices)) {
      const expected = typeof put.sha256 === "string" ? put.sha256.trim().toLowerCase() : "";
      if (!HEX64_RE3.test(expected)) {
        throw new Error(`refused: splice put for "${cleanPath}" requires a valid 64-hex sha256`);
      }
      const basePath = (put.base.path ?? cleanPath).replace(/^\/+/, "");
      const baseFound = await this.read(
        put.base.capsuleKappa,
        put.base.branch ?? "refs/heads/main",
        basePath
      );
      if (!baseFound) {
        throw new Error(
          `refused: base blob "${basePath}" not found in held capsule ${put.base.capsuleKappa}`
        );
      }
      bytes = applyByteSplices(baseFound.bytes, put.splices);
    } else if (put.fromCapsule) {
      const other = new _VerdantDiskForge({
        custodyDir: this.custodyDir,
        wasmPath: this.wasmPath,
        fetchImpl: this.fetchImpl
      });
      const found = await other.read(
        put.fromCapsule.capsuleKappa,
        put.fromCapsule.branch ?? "refs/heads/main",
        put.fromCapsule.path
      );
      if (!found) {
        throw new Error(
          `refused: blob ${put.fromCapsule.path} not found in held capsule ${put.fromCapsule.capsuleKappa}`
        );
      }
      bytes = found.bytes;
    } else {
      throw new Error(
        `refused: put for "${cleanPath}" missing bytes, bytesBase64, url, base+splices, or fromCapsule`
      );
    }
    if (put.sha256) {
      const expected = put.sha256.trim().toLowerCase();
      const actual = sha256Hex2(bytes);
      if (actual !== expected) {
        throw new Error(`refused: sha256 mismatch for ${cleanPath} (${actual} != ${expected})`);
      }
    }
    return { path: cleanPath, bytes };
  }
  /**
   * Pure-Verdant in-browser forge write (`VE-87`, `VE-89`, `VE-95`, `VE-97`):
   * Runs `verdant-vcs.wasm` (`vcs_open`, `vcs_list`, `vcs_read`, `vcs_commit`, `vcs_shard`)
   * AND Studio's own `studioGate` (`self-runtime/browser/studio-gate.mjs` + `startGateInline`)
   * completely inside headless Chromium (`--js-flags=--stack-size=32768`).
   *
   * Zero `git` CLI anywhere; Node acts strictly as a verified byte relay for custody shards,
   * VE-97 prover blobs (Git SHA-1 verified), verified puts, and persisted output shards.
   */
  async runInBrowserForgeWrite(pin, req, fromBranch, parentCommit, preResolvedPuts, deletes) {
    const prismpmKappa = (req.prismpmKappa ?? STUDIO_PRISMPM_PIN.capsuleKappa).toLowerCase();
    const prismpmRef = req.prismpmRef ?? STUDIO_PRISMPM_PIN.ref;
    const prismpmHeld = this.hasCompleteDataShards(prismpmKappa);
    const bin = findHeadlessChromiumBinary();
    if (!bin) {
      return {
        name: "studio.prism-code",
        ok: false,
        refused: "no headless Chromium binary found for in-page verdantForge + studioGate execution",
        gates: []
      };
    }
    let readPrismPmFile;
    let proverSourceLabel = "custody:stitch://verdant/prismpm";
    if (prismpmHeld.ok) {
      const prismpmForge = new _VerdantDiskForge({
        custodyDir: this.custodyDir,
        wasmPath: this.wasmPath,
        fetchImpl: this.fetchImpl
      });
      await prismpmForge.openHistory(prismpmKappa);
      readPrismPmFile = async (rel) => {
        const found = await prismpmForge.read(prismpmKappa, prismpmRef, rel);
        return found ? found.bytes : null;
      };
    } else {
      const proverCacheDir = join2(dirname(this.wasmPath), "prover");
      mkdirSync2(proverCacheDir, { recursive: true });
      const sourceCachePath = join2(proverCacheDir, "source.json");
      let slice;
      try {
        let rawSlice;
        if (existsSync2(sourceCachePath)) {
          rawSlice = JSON.parse(readFileSync2(sourceCachePath, "utf8"));
        } else {
          const r = await this.fetchImpl(new URL("source.json", STUDIO_PRISMPM_PIN.proverSliceUrl).href);
          if (!r.ok) {
            throw new Error(`HTTP ${r.status} fetching prover/source.json`);
          }
          const txt = await r.text();
          rawSlice = JSON.parse(txt);
          writeFileSync2(sourceCachePath, txt);
        }
        const s = rawSlice;
        if (s.spec !== "verdant/service-slice/1" || s.capsuleKappa?.toLowerCase() !== prismpmKappa || s.commit !== prismpmRef || !Array.isArray(s.files)) {
          throw new Error(
            `refused: prover/source.json does not match pinned ${prismpmKappa}@${prismpmRef}`
          );
        }
        slice = s;
      } catch (err) {
        return {
          ok: false,
          refused: `studioGate failed to load VE-97 stitch://verdant/prover slice: ${err instanceof Error ? err.message : String(err)}`,
          gates: [
            {
              name: "studio.prism-code",
              passed: false,
              report: { refused: err instanceof Error ? err.message : String(err) }
            }
          ]
        };
      }
      const slicePrefix = slice.prefix || "sdk/npm/prism-code/";
      const blobByRel = new Map(slice.files.map((f) => [f.path, f.blob.toLowerCase()]));
      proverSourceLabel = `VE-97:stitch://verdant/prover(${slice.files.length} blobs)`;
      readPrismPmFile = async (rel) => {
        const clean = rel.replace(/^\/+/, "");
        if (!clean.startsWith(slicePrefix)) return null;
        const inner = clean.slice(slicePrefix.length);
        const expectedBlob = blobByRel.get(inner);
        if (!expectedBlob) return null;
        const cachedFile = join2(proverCacheDir, inner);
        if (existsSync2(cachedFile)) {
          const cachedBytes = new Uint8Array(readFileSync2(cachedFile));
          if (gitBlobSha1Hex(cachedBytes) === expectedBlob) {
            return cachedBytes;
          }
        }
        const r = await this.fetchImpl(new URL(inner, STUDIO_PRISMPM_PIN.proverSliceUrl).href);
        if (!r.ok) {
          throw new Error(`refused: prover blob ${inner} fetch failed (${r.status})`);
        }
        const fetchedBytes = new Uint8Array(await r.arrayBuffer());
        const actualBlob = gitBlobSha1Hex(fetchedBytes);
        if (actualBlob !== expectedBlob) {
          throw new Error(
            `refused: prover blob ${inner} Git SHA-1 mismatch (${actualBlob} != ${expectedBlob})`
          );
        }
        mkdirSync2(dirname(cachedFile), { recursive: true });
        writeFileSync2(cachedFile, fetchedBytes);
        return fetchedBytes;
      };
    }
    const token = randomBytes2(16).toString("hex");
    const MIME = {
      ".mjs": "application/javascript; charset=utf-8",
      ".js": "application/javascript; charset=utf-8",
      ".json": "application/json; charset=utf-8",
      ".wasm": "application/wasm",
      ".gz": "application/octet-stream",
      ".html": "text/html; charset=utf-8"
    };
    const mimeFor = (p) => {
      for (const [ext, ct] of Object.entries(MIME)) {
        if (p.endsWith(ext)) return ct;
      }
      return "application/octet-stream";
    };
    let resolveWrite;
    let rejectWrite;
    const gateStartMs = Date.now();
    const writeDone = new Promise((res, rej) => {
      resolveWrite = res;
      rejectWrite = rej;
    });
    const putDescriptors = preResolvedPuts.map(
      (p, idx) => p.kind === "bytes" ? { kind: "bytes", path: p.path, index: idx } : {
        kind: "splice",
        path: p.path,
        sha256: p.sha256,
        baseBranch: p.baseBranch,
        basePath: p.basePath,
        splices: p.splices
      }
    );
    const server = createServer2(async (httpReq, res) => {
      const url = new URL(httpReq.url ?? "/", "http://127.0.0.1");
      if (url.pathname === "/forge-runner.html") {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const commitConfig = {
          pin,
          parentCommit,
          branch: req.branch,
          fromBranch,
          message: req.message,
          author: req.author,
          seconds: req.time ?? Math.floor(Date.now() / 1e3),
          puts: putDescriptors,
          deletes
        };
        const runnerHtml = `<!doctype html>
<html><head><meta charset="utf-8"><title>Verdant In-Page Forge</title></head>
<body>
<script type="module">
const TOKEN = ${JSON.stringify(token)};
const CFG = ${JSON.stringify(commitConfig)};
const LEXLEAN = ${JSON.stringify(STUDIO_LEXLEAN_PIN)};
const KERNEL = ${JSON.stringify(STUDIO_KERNEL_PINS)};
const STCH2_HEADER = 80;
const MAGIC_BYTES = 16;
const LEN_BYTES = 8;
const te = new TextEncoder();
const td = new TextDecoder();

async function postStage(stage) {
  try {
    await fetch('/gate-stage?token=' + encodeURIComponent(TOKEN) + '&stage=' + encodeURIComponent(String(stage)));
  } catch {}
}
async function postResult(payload) {
  await fetch('/gate-result?token=' + encodeURIComponent(TOKEN), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
async function sha256Hex(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
function b64ToBytes(b64) {
  if (!b64) return new Uint8Array(0);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function applySplices(base, splices) {
  const norm = splices.map((s) => ({
    offset: Number(s.offset),
    deleteLength: Number(s.deleteLength),
    insertBytes: b64ToBytes(s.insertBase64 || ''),
  })).sort((a, b) => a.offset - b.offset);
  let cursor = 0;
  const parts = [];
  let total = 0;
  for (const s of norm) {
    if (s.offset < cursor || s.offset + s.deleteLength > base.byteLength) {
      throw new Error('refused: invalid splice bounds at ' + s.offset);
    }
    if (s.offset > cursor) {
      const sl = base.subarray(cursor, s.offset);
      parts.push(sl); total += sl.byteLength;
    }
    if (s.insertBytes.byteLength > 0) {
      parts.push(s.insertBytes); total += s.insertBytes.byteLength;
    }
    cursor = s.offset + s.deleteLength;
  }
  if (cursor < base.byteLength) {
    const tail = base.subarray(cursor);
    parts.push(tail); total += tail.byteLength;
  }
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) { out.set(p, pos); pos += p.byteLength; }
  return out;
}

try {
  await postStage('wasm-instantiate');
  const wasmBytes = new Uint8Array(await (await fetch('/verdant-vcs.wasm?token=' + encodeURIComponent(TOKEN))).arrayBuffer());
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = instance.exports;
  const mem = (ptr, len) => new Uint8Array(wasm.memory.buffer, ptr, len);
  function callVcs(name, json, payloads = [], args = []) {
    const head = te.encode(JSON.stringify(json));
    const total = 4 + head.length + payloads.reduce((n, b) => n + b.length, 0);
    const view = mem(wasm.vcs_request_reserve(total), total);
    new DataView(view.buffer, view.byteOffset, 4).setUint32(0, head.length, true);
    view.set(head, 4);
    let at = 4 + head.length;
    for (const b of payloads) { view.set(b, at); at += b.length; }
    const ok = wasm[name](...args);
    const out = mem(wasm.vcs_out_ptr(), wasm.vcs_out_len());
    const jlen = new DataView(out.buffer, out.byteOffset, 4).getUint32(0, true);
    const reply = JSON.parse(td.decode(out.subarray(4, 4 + jlen)));
    if (!ok) throw new Error('Refused: ' + (reply.refusal || name + ' failed'));
    return { reply, bytes: out.slice(4 + jlen) };
  }

  await postStage('vcs-open-shards');
  const pin = CFG.pin;
  // The host selects distinct verified STCH2 shards across all n indices and rebuilds the pinned
  // capsule (Codex evt-0777a4cc1307); the page checks its length and whole SHA-256 before vcs_open.
  const capRes = await fetch('/capsule/' + pin.capsuleKappa + '?token=' + encodeURIComponent(TOKEN));
  if (!capRes.ok) throw new Error('Capsule unavailable (' + capRes.status + '): ' + (await capRes.text()));
  const capsule = new Uint8Array(await capRes.arrayBuffer());
  if (capsule.byteLength !== pin.capsuleByteLen) {
    throw new Error('Capsule length ' + capsule.byteLength + ' != pinned ' + pin.capsuleByteLen);
  }
  const capHex = await sha256Hex(capsule);
  if (capHex !== pin.capsuleKappa) throw new Error('Capsule SHA-256 ' + capHex + ' != pinned ' + pin.capsuleKappa);
  const shards = [capsule];
  const at = (offset, len) => capsule.slice(offset, offset + len);
  if (td.decode(at(0, MAGIC_BYTES)) !== 'VDNT_GIT_HIST_V1') {
    throw new Error(pin.name + ' is not a Verdant Git history capsule');
  }
  const metaLen = Number(new DataView(at(MAGIC_BYTES, LEN_BYTES).buffer).getBigUint64(0));
  const packStart = MAGIC_BYTES + LEN_BYTES + metaLen;
  const packLen = pin.capsuleByteLen - packStart;
  const dst = mem(wasm.vcs_pack_reserve(packLen), packLen);
  dst.set(capsule.subarray(packStart, packStart + packLen));
  shards.length = 0;
  const openRes = callVcs('vcs_open', { refs: pin.refs, head: pin.head });
  if (String(openRes.reply.capsuleKappa || '').toLowerCase() !== pin.capsuleKappa) {
    throw new Error('Capsule kappa mismatch: ' + openRes.reply.capsuleKappa + ' != ' + pin.capsuleKappa);
  }
  await postStage('vcs-opened');

  const vcsRead = (commit, path) => {
    const r = callVcs('vcs_read', { commit, path });
    return r.reply.missing ? null : r.bytes;
  };
  const vcsList = (commit, prefix = '') => callVcs('vcs_list', { commit, prefix }).reply.paths || [];

  // Resolve all puts in-page (verifying splice results against expected SHA-256)
  const resolvedPuts = [];
  for (const p of CFG.puts) {
    if (p.kind === 'bytes') {
      const r = await fetch('/put/' + p.index + '?token=' + encodeURIComponent(TOKEN));
      if (!r.ok) throw new Error('Failed to fetch put ' + p.path);
      resolvedPuts.push({ path: p.path, bytes: new Uint8Array(await r.arrayBuffer()) });
    } else {
      const baseCommit = pin.refs[p.baseBranch] || p.baseBranch;
      const baseBytes = vcsRead(baseCommit, p.basePath);
      if (!baseBytes) throw new Error('Base blob missing for splice: ' + p.basePath);
      const spliced = applySplices(baseBytes, p.splices);
      const actualSha = await sha256Hex(spliced);
      if (actualSha !== p.sha256) {
        throw new Error('Splice sha256 mismatch for ' + p.path + ': ' + actualSha + ' != ' + p.sha256);
      }
      resolvedPuts.push({ path: p.path, bytes: spliced });
    }
  }
  const putMap = new Map(resolvedPuts.map((p) => [p.path, p.bytes]));
  const delSet = new Set(CFG.deletes);

  const tree = {
    read: (path) => {
      const clean = path.replace(/^\\/+/, '');
      if (putMap.has(clean)) return putMap.get(clean);
      if (delSet.has(clean)) return null;
      return vcsRead(CFG.parentCommit, clean);
    },
    list: (prefix = '') => {
      const cleanPrefix = prefix.replace(/^\\/+/, '').replace(/\\/+$/, '');
      const baseList = vcsList(CFG.parentCommit, cleanPrefix).filter((p) => !delSet.has(p));
      const set = new Set(baseList);
      for (const p of putMap.keys()) {
        if (!cleanPrefix || p === cleanPrefix || p.startsWith(cleanPrefix + '/')) set.add(p);
      }
      return Array.from(set).sort();
    },
  };

  // Load Studio's own studio-gate.mjs & studio-gate-core.mjs directly from in-page verdant-vcs.wasm tree!
  const gateBytes = tree.read('self-runtime/browser/studio-gate.mjs');
  const coreBytes = tree.read('self-runtime/browser/studio-gate-core.mjs');
  if (!gateBytes || !coreBytes) throw new Error('Candidate tree missing self-runtime/browser/studio-gate*.mjs');
  const gateModUrl = URL.createObjectURL(new Blob([gateBytes], { type: 'application/javascript' }));
  const coreModUrl = URL.createObjectURL(new Blob([coreBytes], { type: 'application/javascript' }));
  const { startGateInline, studioGate } = await import(gateModUrl);

  const base = new URL('/prismpm/sdk/npm/prism-code/', location.origin);
  const pinned = (k, encoding) => ({ url: new URL('wasm/pinned/' + k.slice(7, 9) + '/' + k.slice(9), base).href, kappa: k, encoding });
  const kernelPins = Object.fromEntries(Object.entries(KERNEL).map(([n, [k, e]]) => [n, pinned(k, e)]));
  const start = {
    lexlean: { url: pinned(LEXLEAN, 'gzip').url, pin: { kappa: LEXLEAN, encoding: 'gzip' } },
    kernel: URL.createObjectURL(new Blob([JSON.stringify(kernelPins)], { type: 'application/json' })),
    base: new URL('src/', base).href,
  };

  await postStage('open-gate');
  const { worker, ready } = startGateInline(coreModUrl, start);
  await ready;
  await postStage('prover-ready');

  const gate = studioGate({ worker, ready, onStage: (s) => { void postStage(s); } });
  const gateResult = await gate(tree);
  await postStage('gate-finished:' + String(gateResult.passed));

  if (!gateResult.passed) {
    await postResult({ ok: false, gateResult });
  } else {
    await postStage('vcs-commit');
    const changes = [
      ...resolvedPuts.map((f) => ({ path: f.path, len: f.bytes.byteLength })),
      ...CFG.deletes.map((path) => ({ path, len: null })),
    ];
    const commitRes = callVcs(
      'vcs_commit',
      {
        branch: CFG.branch,
        ...(CFG.fromBranch === null ? {} : { from: CFG.fromBranch }),
        message: CFG.message,
        identity: CFG.author,
        seconds: CFG.seconds,
        changes,
      },
      resolvedPuts.map((f) => f.bytes),
    );
    const nextKappa = String(commitRes.reply.capsuleKappa).toLowerCase();
    const nextPin = {
      ...pin,
      capsuleKappa: nextKappa,
      capsuleByteLen: Number(commitRes.reply.capsuleByteLen),
      refs: commitRes.reply.refs,
      closure: commitRes.reply.closure,
    };
    await postStage('vcs-shard:' + pin.totalShardsN);
    for (let i = 0; i < pin.totalShardsN; i++) {
      const sh = callVcs('vcs_shard', {}, [], [pin.dataShardsK, pin.totalShardsN, i]);
      const up = await fetch('/custody-out/' + nextKappa + '/shard-' + i + '.stch?token=' + encodeURIComponent(TOKEN), {
        method: 'POST',
        body: sh.bytes,
      });
      if (!up.ok) throw new Error('Failed to store shard-' + i + ' (' + up.status + ')');
    }
    const pinUp = await fetch('/custody-out/' + nextKappa + '/pin.json?token=' + encodeURIComponent(TOKEN), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(nextPin, null, 2) + '\\n',
    });
    if (!pinUp.ok) throw new Error('Failed to store pin.json (' + pinUp.status + ')');
    await postStage('committed:' + String(commitRes.reply.commit).slice(0, 8));
    await postResult({
      ok: true,
      commit: String(commitRes.reply.commit),
      pin: nextPin,
      gateResult,
    });
  }
} catch (err) {
  await postResult({ ok: false, error: String(err && err.stack || err && err.message || err) });
}
</script>
</body></html>`;
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" }).end(runnerHtml);
        return;
      }
      if (url.pathname === "/verdant-vcs.wasm") {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        res.writeHead(200, { "Content-Type": "application/wasm" }).end(readFileSync2(this.wasmPath));
        return;
      }
      if (url.pathname.startsWith("/capsule/")) {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const kappa3 = url.pathname.slice("/capsule/".length);
        if (kappa3 !== pin.capsuleKappa) {
          res.writeHead(400).end("not the pinned capsule");
          return;
        }
        try {
          const held = [];
          for (let i = 0; i < pin.totalShardsN; i++) {
            const f = join2(this.custodyDir, kappa3, `shard-${i}.stch`);
            if (existsSync2(f)) held.push(new Uint8Array(readFileSync2(f)));
          }
          const r = await recoverStch2KofN(held, kappa3);
          if (r.manifestRootHex !== kappa3 || r.capsuleBytes.byteLength !== pin.capsuleByteLen) {
            throw new Error(`refused: shards rebuilt ${r.manifestRootHex}, not pinned ${kappa3}`);
          }
          res.writeHead(200, { "Content-Type": "application/octet-stream" }).end(Buffer.from(r.capsuleBytes));
        } catch (err) {
          res.writeHead(409).end(err instanceof Error ? err.message : String(err));
        }
        return;
      }
      if (url.pathname.startsWith("/custody/")) {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const parts = url.pathname.slice("/custody/".length).split("/");
        const kappa3 = parts[0] ?? "";
        const file = parts[1] ?? "";
        if (!HEX64_RE3.test(kappa3) || !/^(pin\.json|shard-\d+\.stch)$/.test(file)) {
          res.writeHead(400).end("bad path");
          return;
        }
        const full = join2(this.custodyDir, kappa3, file);
        if (!existsSync2(full)) {
          res.writeHead(404).end("not found");
          return;
        }
        res.writeHead(200, { "Content-Type": "application/octet-stream" }).end(readFileSync2(full));
        return;
      }
      if (url.pathname.startsWith("/put/")) {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const idx = Number(url.pathname.slice("/put/".length));
        const item = preResolvedPuts[idx];
        if (!item || item.kind !== "bytes") {
          res.writeHead(404).end("not found");
          return;
        }
        res.writeHead(200, { "Content-Type": "application/octet-stream" }).end(Buffer.from(item.bytes));
        return;
      }
      if (url.pathname.startsWith("/custody-out/") && httpReq.method === "POST") {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const parts = url.pathname.slice("/custody-out/".length).split("/");
        const kappa3 = parts[0] ?? "";
        const file = parts[1] ?? "";
        if (!HEX64_RE3.test(kappa3) || !/^(pin\.json|shard-\d+\.stch)$/.test(file)) {
          res.writeHead(400).end("bad path");
          return;
        }
        const chunks = [];
        httpReq.on("data", (c) => chunks.push(c));
        httpReq.on("end", () => {
          const outDir = join2(this.custodyDir, kappa3);
          mkdirSync2(outDir, { recursive: true });
          writeFileSync2(join2(outDir, file), Buffer.concat(chunks));
          res.writeHead(200).end("ok");
        });
        return;
      }
      if (url.pathname.startsWith("/prismpm/")) {
        const rel = decodeURIComponent(url.pathname.slice("/prismpm/".length));
        try {
          const bytes = await readPrismPmFile(rel);
          if (!bytes) {
            res.writeHead(404).end("not found");
            return;
          }
          res.writeHead(200, { "Content-Type": mimeFor(rel) }).end(Buffer.from(bytes));
        } catch (err) {
          res.writeHead(502).end(err instanceof Error ? err.message : String(err));
        }
        return;
      }
      if (url.pathname === "/gate-stage") {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const stage = url.searchParams.get("stage") ?? "unknown";
        const elapsedS = Math.round((Date.now() - gateStartMs) / 1e3);
        process.stdout.write(`[verdantForge +${elapsedS}s] stage=${stage}
`);
        res.writeHead(200).end("ok");
        return;
      }
      if (url.pathname === "/gate-result" && httpReq.method === "POST") {
        if (url.searchParams.get("token") !== token) {
          res.writeHead(403).end("forbidden");
          return;
        }
        const chunks = [];
        httpReq.on("data", (c) => chunks.push(c));
        httpReq.on("end", () => {
          try {
            const payload = JSON.parse(Buffer.concat(chunks).toString("utf8"));
            res.writeHead(200).end("ok");
            const annotate = (g2) => ({
              ...g2,
              report: g2.report && typeof g2.report === "object" ? {
                ...g2.report,
                proverSource: proverSourceLabel,
                vcsEngine: "in-page:verdant-vcs.wasm(VE-87/89)",
                v8StackSizeKiB: 32768
              } : g2.report
            });
            if (payload.ok && payload.pin && payload.gateResult) {
              resolveWrite({
                ok: true,
                pin: payload.pin,
                commit: payload.commit,
                parentCapsuleKappa: pin.capsuleKappa,
                gates: [annotate(payload.gateResult)]
              });
            } else if (payload.gateResult) {
              const g2 = annotate(payload.gateResult);
              resolveWrite({
                ok: false,
                refused: `gate ${g2.name} refused commit`,
                gates: [g2]
              });
            } else {
              resolveWrite({
                ok: false,
                refused: payload.error ?? "in-page verdantForge execution failed",
                gates: [
                  {
                    name: "studio.prism-code",
                    passed: false,
                    report: {
                      refused: payload.error ?? "in-page verdantForge execution failed",
                      proverSource: proverSourceLabel,
                      vcsEngine: "in-page:verdant-vcs.wasm(VE-87/89)",
                      v8StackSizeKiB: 32768
                    }
                  }
                ]
              });
            }
          } catch (err) {
            res.writeHead(400).end("bad json");
            rejectWrite(err instanceof Error ? err : new Error(String(err)));
          }
        });
        return;
      }
      res.writeHead(404).end("not found");
    });
    await new Promise((r) => server.listen(0, "127.0.0.1", () => r()));
    const addr = server.address();
    if (!addr || typeof addr === "string") {
      server.close();
      throw new Error("failed to bind in-page verdantForge loopback server");
    }
    const args = [
      "--no-sandbox",
      "--disable-gpu",
      "--disable-dev-shm-usage",
      "--js-flags=--stack-size=32768",
      "--remote-debugging-port=0",
      `http://127.0.0.1:${addr.port}/forge-runner.html?token=${token}`
    ];
    if (!bin.includes("headless")) args.unshift("--headless=new");
    const child = spawn2(bin, args, { stdio: ["ignore", "ignore", "pipe"] });
    const timeout = setTimeout(
      () => rejectWrite(new Error("refused: in-page verdantForge + studioGate timed out after 2400s")),
      24e5
    );
    try {
      return await writeDone;
    } finally {
      clearTimeout(timeout);
      child.kill("SIGTERM");
      server.close();
    }
  }
  async write(req) {
    const authorPrismId = req.author.split(/\s+/)[0] ?? "";
    validateNonMainBranch(req.branch, {
      allowMainForStudioLane: req.allowMainForStudioLane,
      authorPrismId
    });
    const pin = this.readPin(req.capsuleKappa);
    const fromBranch = req.from ?? null;
    if (fromBranch !== null && pin.refs[req.branch]) {
      throw new Error(`refused: ${pin.name} already has ${req.branch}; omit "from" when updating an existing branch`);
    }
    const parentCommit = pin.refs[fromBranch ?? req.branch];
    if (!parentCommit) {
      throw new Error(`refused: ${pin.name} has no branch "${fromBranch ?? req.branch}"`);
    }
    const deletes = (req.deletes ?? []).map((d) => d.replace(/^\/+/, "")).filter(Boolean);
    if (!req.customGate) {
      const preResolved = [];
      for (const p of req.puts ?? []) {
        const cleanPath = p.path.replace(/^\/+/, "");
        if (!cleanPath || cleanPath.includes("..")) {
          throw new Error(`refused: invalid write path "${p.path}"`);
        }
        if (p.base && Array.isArray(p.splices) && p.base.capsuleKappa.trim().toLowerCase() === pin.capsuleKappa) {
          const expected = typeof p.sha256 === "string" ? p.sha256.trim().toLowerCase() : "";
          if (!HEX64_RE3.test(expected)) {
            throw new Error(`refused: splice put for "${cleanPath}" requires a valid 64-hex sha256`);
          }
          preResolved.push({
            kind: "splice",
            path: cleanPath,
            sha256: expected,
            baseBranch: p.base.branch ?? "refs/heads/main",
            basePath: (p.base.path ?? cleanPath).replace(/^\/+/, ""),
            splices: p.splices
          });
        } else {
          const resolved = await this.resolvePutBytes(p);
          preResolved.push({ kind: "bytes", path: resolved.path, bytes: resolved.bytes });
        }
      }
      return this.runInBrowserForgeWrite(pin, req, fromBranch, parentCommit, preResolved, deletes);
    }
    const wasm = await this.ensureWasm();
    await this.openHistory(pin.capsuleKappa);
    const resolvedPuts = [];
    for (const p of req.puts ?? []) {
      resolvedPuts.push(await this.resolvePutBytes(p));
    }
    const putMap = new Map(resolvedPuts.map((p) => [p.path, p.bytes]));
    const delSet = new Set(deletes);
    const { reply: listReply } = this.callWasm(wasm, "vcs_list", { commit: parentCommit, prefix: "" });
    const basePaths = Array.isArray(listReply.paths) ? listReply.paths : [];
    const candidateTree = {
      commit: parentCommit,
      read: (path) => {
        const clean = path.replace(/^\/+/, "");
        if (putMap.has(clean)) return putMap.get(clean);
        if (delSet.has(clean)) return null;
        const r = this.callWasm(wasm, "vcs_read", { commit: parentCommit, path: clean });
        return r.reply.missing ? null : r.bytes;
      },
      list: (prefix = "") => {
        const cleanPrefix = prefix.replace(/^\/+/, "").replace(/\/+$/, "");
        const out = new Set(
          basePaths.filter(
            (p) => !delSet.has(p) && (!cleanPrefix || p === cleanPrefix || p.startsWith(`${cleanPrefix}/`))
          )
        );
        for (const p of putMap.keys()) {
          if (!cleanPrefix || p === cleanPrefix || p.startsWith(`${cleanPrefix}/`)) {
            out.add(p);
          }
        }
        return Array.from(out).sort();
      }
    };
    const gateResult = await req.customGate(candidateTree);
    if (!gateResult.passed) {
      return {
        ok: false,
        refused: `gate ${gateResult.name} refused commit`,
        gates: [gateResult]
      };
    }
    const changes = [
      ...resolvedPuts.map((f) => ({ path: f.path, len: f.bytes.byteLength })),
      ...deletes.map((path) => ({ path, len: null }))
    ];
    const { reply } = this.callWasm(
      wasm,
      "vcs_commit",
      {
        branch: req.branch,
        ...fromBranch === null ? {} : { from: fromBranch },
        message: req.message,
        identity: req.author,
        seconds: req.time ?? Math.floor(Date.now() / 1e3),
        changes
      },
      resolvedPuts.map((f) => f.bytes)
    );
    const nextKappa = String(reply.capsuleKappa).toLowerCase();
    const nextPin = {
      ...pin,
      capsuleKappa: nextKappa,
      capsuleByteLen: Number(reply.capsuleByteLen),
      refs: reply.refs,
      closure: reply.closure
    };
    const nextDir = join2(this.custodyDir, nextKappa);
    mkdirSync2(nextDir, { recursive: true });
    for (let i = 0; i < pin.totalShardsN; i++) {
      const { bytes } = this.callWasm(wasm, "vcs_shard", {}, [], [pin.dataShardsK, pin.totalShardsN, i]);
      writeFileSync2(join2(nextDir, `shard-${i}.stch`), bytes);
    }
    writeFileSync2(join2(nextDir, "pin.json"), `${JSON.stringify(nextPin, null, 2)}
`);
    this.openState = { pin: nextPin, closure: reply.closure };
    return {
      ok: true,
      pin: nextPin,
      commit: String(reply.commit),
      parentCapsuleKappa: pin.capsuleKappa,
      gates: [gateResult]
    };
  }
};
var ForgeProposalAssembler = class {
  constructor() {
    this.chunkBuckets = /* @__PURE__ */ new Map();
  }
  ingest(senderPrismId, data2) {
    if (!data2 || typeof data2 !== "object") return { ready: false };
    if (typeof data2.forgeWriteId === "string" && Number.isInteger(data2.chunkIndex) && Number.isInteger(data2.totalChunks) && typeof data2.chunkData === "string") {
      const total = Number(data2.totalChunks);
      const idx = Number(data2.chunkIndex);
      if (total < 1 || total > 256 || idx < 0 || idx >= total) {
        return { ready: false, error: `refused: invalid forge chunk bounds (${idx}/${total})` };
      }
      const key = `${senderPrismId}::${data2.forgeWriteId}`;
      let bucket = this.chunkBuckets.get(key);
      if (!bucket) {
        bucket = { totalChunks: total, parts: /* @__PURE__ */ new Map() };
        this.chunkBuckets.set(key, bucket);
      }
      if (bucket.totalChunks !== total) {
        return { ready: false, error: "refused: conflicting totalChunks in forge write proposal" };
      }
      bucket.parts.set(idx, data2.chunkData);
      if (bucket.parts.size < total) {
        return { ready: false };
      }
      let joined = "";
      for (let i = 0; i < total; i++) {
        joined += bucket.parts.get(i) ?? "";
      }
      this.chunkBuckets.delete(key);
      try {
        const parsed = JSON.parse(joined);
        if (typeof parsed.branch !== "string" && typeof parsed.message !== "string" && !Array.isArray(parsed.steps)) {
          return { ready: false };
        }
        return this.validatePayload(parsed);
      } catch (err) {
        return {
          ready: false,
          error: `refused: malformed chunked forge proposal JSON: ${err instanceof Error ? err.message : String(err)}`
        };
      }
    }
    if (typeof data2.capsuleKappa === "string" && HEX64_RE3.test(data2.capsuleKappa) && typeof data2.branch === "string" && typeof data2.message === "string") {
      return this.validatePayload(data2);
    }
    return { ready: false };
  }
  validatePayload(data2) {
    const capsuleKappa = String(data2.capsuleKappa ?? "").trim().toLowerCase();
    const branch = String(data2.branch ?? "").trim();
    const message = String(data2.message ?? "").trim();
    if (!HEX64_RE3.test(capsuleKappa) || !branch || !message) {
      return { ready: false, error: "refused: forge proposal requires capsuleKappa, branch, and message" };
    }
    const puts = Array.isArray(data2.puts) ? data2.puts : [];
    const deletes = Array.isArray(data2.deletes) ? data2.deletes.map(String) : [];
    if (puts.length === 0 && deletes.length === 0) {
      return { ready: false, error: "refused: forge proposal must specify at least one put or delete" };
    }
    return {
      ready: true,
      payload: {
        capsuleKappa,
        branch,
        from: typeof data2.from === "string" ? data2.from : null,
        puts,
        deletes,
        message,
        time: typeof data2.time === "number" ? data2.time : void 0
      }
    };
  }
};
async function runSelfTest() {
  const cwd = process.cwd();
  const custodyDir = join2(cwd, ".verdant", "custody");
  const wasmPath = join2(cwd, ".verdant", "forge", "verdant-vcs.wasm");
  const forge = new VerdantDiskForge({ custodyDir, wasmPath });
  const studioKappa = "36349e198411a5688097a712768864249d4b1a993d8e483c86b031ff97031568";
  const t0 = Date.now();
  const listed = await forge.tree(studioKappa, "refs/heads/main", "self-runtime/browser");
  const gateFile = await forge.read(studioKappa, "refs/heads/main", "self-runtime/browser/studio-gate.mjs");
  if (!gateFile || listed.paths.length === 0) {
    throw new Error("self-test failed to read peer-held Studio tree");
  }
  let mainRefused = false;
  try {
    await forge.write({
      capsuleKappa: studioKappa,
      branch: "refs/heads/main",
      puts: [{ path: "README.md", bytes: "nope" }],
      message: "should fail",
      author: "Test <prism:test>"
    });
  } catch (err) {
    mainRefused = /refs\/heads\/main/.test(String(err));
  }
  if (!mainRefused) throw new Error("expected refs/heads/main write to be refused");
  const gateRefusal = await forge.write({
    capsuleKappa: studioKappa,
    branch: "refs/heads/test/selftest",
    from: "refs/heads/main",
    puts: [{ path: "README.md", bytes: "test", sha256: sha256Hex2(te10.encode("test")) }],
    message: "gate refusal check",
    author: "Test <prism:test>"
  });
  if (gateRefusal.ok) {
    throw new Error("expected write without prismpm custody to be refused by studioGate");
  }
  console.log(
    `verdant-forge-bridge: SELF-TEST PASS \xB7 capsule=${studioKappa.slice(0, 12)}\u2026 \xB7 commit=${listed.commit.slice(0, 8)} \xB7 browserFiles=${listed.paths.length} \xB7 gateJsSha=${gateFile.sha256.slice(0, 12)}\u2026 \xB7 mainBlocked=true \xB7 missingPrismpmRefused=true \xB7 ${Date.now() - t0}ms`
  );
}
if (process.argv[1] && resolve3(process.argv[1]) === resolve3(import.meta.filename)) {
  if (process.argv.includes("--self-test")) {
    void runSelfTest().catch((err) => {
      console.error("verdant-forge-bridge: SELF-TEST FAILED:", err);
      process.exit(1);
    });
  }
}

// scripts/verdant-mcp-server.ts
init_verdantEncryptedChat();
init_verdantPushClient();
import { createHash as createHash4 } from "node:crypto";

// scripts/verdant-mcp-studio-adapter.ts
import { execFileSync, spawn as spawn3 } from "node:child_process";
import { createHash as createHash3, randomBytes as randomBytes3, randomUUID } from "node:crypto";
import {
  copyFileSync,
  existsSync as existsSync3,
  mkdirSync as mkdirSync4,
  mkdtempSync,
  readdirSync as readdirSync2,
  readFileSync as readFileSync3,
  renameSync,
  rmSync,
  writeFileSync as writeFileSync3
} from "node:fs";
import { readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join as join4 } from "node:path";

// scripts/verdant-native-push-owner.ts
import { createHash as createHash2 } from "node:crypto";
import { lstatSync, mkdirSync as mkdirSync3, realpathSync, unlinkSync } from "node:fs";
import { createConnection, createServer as createServer3 } from "node:net";
import { join as join3 } from "node:path";
var VerdantNativePushOwner = class {
  constructor(dataDir, underLock) {
    this.dataDir = dataDir;
    this.underLock = underLock;
    this.watchers = /* @__PURE__ */ new Set();
    this.generation = 0;
  }
  socketPath() {
    const name = createHash2("sha256").update(realpathSync(this.dataDir)).digest("hex").slice(0, 32);
    if (process.platform === "win32") return "\\\\.\\pipe\\verdant-push-" + name;
    const uid = process.getuid();
    const root = join3("/tmp", "verdant-push-owner-" + uid);
    mkdirSync3(root, { recursive: true, mode: 448 });
    const st = lstatSync(root);
    if (!st.isDirectory() || st.uid !== uid || (st.mode & 63) !== 0)
      throw new Error("refused: push ownership socket directory must be private to the current user");
    return join3(root, name + ".sock");
  }
  async acquire(onOwnerGone) {
    const generation = this.generation;
    return this.underLock(async () => {
      if (generation !== this.generation) return false;
      if (this.server) return true;
      if (this.watcher) return false;
      const path = this.socketPath();
      const existing = createConnection(path);
      const connected = await new Promise((resolve5, reject) => {
        existing.once("connect", () => resolve5(true));
        existing.once("error", (err) => {
          if (err.code === "ENOENT" || err.code === "ECONNREFUSED") resolve5(false);
          else reject(err);
        });
      });
      if (generation !== this.generation) {
        existing.destroy();
        return false;
      }
      if (connected) {
        this.watcher = existing;
        existing.unref();
        existing.once("close", () => {
          if (this.watcher !== existing) return;
          this.watcher = void 0;
          onOwnerGone();
        });
        return false;
      }
      existing.destroy();
      if (process.platform !== "win32") {
        try {
          if (!lstatSync(path).isSocket()) throw new Error("refused: push ownership path is not a socket");
          unlinkSync(path);
        } catch (err) {
          if (err.code !== "ENOENT") throw err;
        }
      }
      const server = createServer3((socket) => {
        this.watchers.add(socket);
        socket.unref();
        socket.once("data", () => socket.destroy());
        socket.on("error", () => socket.destroy());
        socket.once("close", () => this.watchers.delete(socket));
      });
      await new Promise((resolve5, reject) => {
        server.once("error", reject);
        server.listen(path, resolve5);
      });
      if (generation !== this.generation) {
        server.close();
        return false;
      }
      server.unref();
      this.server = server;
      return true;
    });
  }
  close() {
    this.generation++;
    const watcher = this.watcher;
    this.watcher = void 0;
    watcher?.destroy();
    this.server?.close();
    this.server = void 0;
    for (const sock of this.watchers) sock.destroy();
    this.watchers.clear();
  }
};

// scripts/verdant-mcp-studio-adapter.ts
init_push_engine();

// src/generated/studio/push-mcp-handlers.mjs
init_push_engine();
var SECRET = ["endpoint", "p256dh", "auth"];
var scrub = (o) => JSON.parse(JSON.stringify(o, (k, v) => SECRET.includes(k) ? void 0 : v));
var handlers = (node) => ({
  verdant_push_profile: async ({ publish } = {}) => {
    const p = await node.profile();
    if (publish) await node.publishProfile(p);
    return scrub(p);
  },
  verdant_push_register: async ({ peer, enc: enc3, ct }) => {
    const sub = JSON.parse(new TextDecoder().decode(await openOffer(node.hpke.sk, unb64u2(enc3), unb64u2(ct))));
    if (!await node.authorized(peer, sub.signedBy)) throw new Error("ERR_UNAUTHORIZED_KEY: the key that registers this subscription is not one " + peer + " authorized");
    await node.store.bind(peer, sub);
    return { registered: peer };
  },
  verdant_push_send: async ({ peer, blockBase64url, urgency = "normal", ttl = 86400 }) => {
    const sub = await node.store.binding(peer);
    if (!sub) throw new Error("ERR_NOT_REGISTERED: " + peer + " has no bound subscription");
    const block2 = unb64u2(blockBase64url), cid = await cidOf(block2);
    if (block2.length > MAX_PLAINTEXT) return { split: true, cid, chunks: Math.ceil(block2.length / MAX_PLAINTEXT) };
    const body = await encryptPush(unb64u2(sub.keys.p256dh), unb64u2(sub.keys.auth), block2);
    const r = await node.fetch(sub.endpoint, { method: "POST", body, headers: {
      "Content-Encoding": "aes128gcm",
      "Content-Type": "application/octet-stream",
      TTL: String(ttl),
      Urgency: urgency,
      Authorization: await vapidHeader(node.vapid.sk, node.vapid.pk, sub.endpoint, node.subject, Math.floor(Date.now() / 1e3))
    } });
    return { cid, transport: r.status === 201 ? "accepted" : "retrying", status: r.status, custody: "none" };
  },
  verdant_push_inbox: async ({ since } = {}) => ({ accepted: await node.store.accepted(since) })
});

// src/generated/studio/forge-has-commits.mjs
var tool = {
  name: "verdant_forge_has_commits",
  description: "Check whether every listed commit is inside a capsule. Give capsuleKappa and either commits or the CID of a push-inbox block that holds {commits}. Answers {presentCount, absent}; absent empty means the source is redundant.",
  inputSchema: {
    type: "object",
    additionalProperties: false,
    required: ["capsuleKappa"],
    properties: {
      capsuleKappa: { type: "string", pattern: "^[0-9a-f]{64}$" },
      commits: { type: "array", items: { type: "string", pattern: "^([0-9a-f]{40}|[0-9a-f]{64})$" } },
      cid: { type: "string" }
    }
  }
};
var Refusal2 = class extends Error {
  constructor(code, why) {
    super("refused " + code + ": " + why);
    this.code = code;
  }
};
var COMMIT = /^([0-9a-f]{40}|[0-9a-f]{64})$/;
async function hasCommits(node, { capsuleKappa, commits, cid }, cidOf2) {
  if (commits === void 0 === (cid === void 0)) throw new Refusal2(commits === void 0 ? "ERR_NO_COMMITS" : "ERR_AMBIGUOUS_INPUT", commits === void 0 ? "give commits or the CID of a push-inbox block that holds them" : "give commits or a push-inbox CID, not both");
  const held = await node.capsuleCommits(capsuleKappa);
  if (!held) throw new Refusal2("ERR_UNKNOWN_CAPSULE", capsuleKappa + " is no capsule this node holds");
  let list = commits;
  if (cid !== void 0) {
    const bytes = await node.inboxBlock(cid);
    if (!bytes || await cidOf2(bytes) !== cid) throw new Refusal2("ERR_NOT_IN_INBOX", cid + " names no verified block of the push inbox");
    try {
      list = JSON.parse(new TextDecoder().decode(bytes)).commits;
    } catch {
      list = void 0;
    }
    if (!Array.isArray(list)) throw new Refusal2("ERR_BAD_BLOCK", "the push-inbox block holds no commits array");
  }
  if (list.length === 0) throw new Refusal2("ERR_NO_COMMITS", "the commit list is empty, so it proves no ancestry");
  const bad = list.find((c) => typeof c !== "string" || !COMMIT.test(c));
  if (bad !== void 0) throw new Refusal2("ERR_BAD_COMMIT", String(bad).slice(0, 80) + " is no Git object name of 40 or 64 lower case hex digits");
  const absent = [...new Set(list)].filter((c) => !held.has(c));
  return { presentCount: new Set(list).size - absent.length, absent };
}

// src/generated/studio/cutover-tools.mjs
var RECEIPT_MAX = 4096;
var Refusal3 = class extends Error {
  constructor(code, why) {
    super("refused " + code + ": " + why);
    this.code = code;
  }
};
var hex2 = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, "0")).join("");
var sha2563 = async (b) => hex2(await globalThis.crypto.subtle.digest("SHA-256", b));
var te11 = new TextEncoder();
var b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
var tools = [
  {
    name: "verdant_custody_put_authority",
    description: "Put an authority into custody by sha256, from a push-inbox CID (raw or verdant/file-manifest/1) or base64 bytes. Answers {ok, sha256, cid, bytes, bindingId, alreadyHeld}.",
    inputSchema: { type: "object", additionalProperties: false, required: ["sha256"], properties: { sha256: { type: "string", pattern: "^[0-9a-f]{64}$" }, pushInboxCid: { type: "string" }, bytesBase64: { type: "string" }, bindingId: { type: "string" }, label: { type: "string" } } }
  },
  {
    name: "verdant_forge_run_queue",
    description: "Queue a steps proposal on a capsule. Steps come from a push-inbox CID. Answers {jobId, status, stage, receipt, diagnostics}.",
    inputSchema: { type: "object", additionalProperties: false, required: ["startCapsuleKappa", "jobLabel"], properties: { startCapsuleKappa: { type: "string", pattern: "^[0-9a-f]{64}$" }, baseCommit: { type: "string", pattern: "^[0-9a-f]{40}$" }, jobLabel: { type: "string" }, stepsManifestCid: { type: "string" }, stepsFileCid: { type: "string" }, stepsSha256: { type: "string", pattern: "^[0-9a-f]{64}$" }, branch: { type: "string", default: "refs/heads/main" }, grantEventIds: { type: "array", items: { type: "string" } }, pushReceiptToPeer: { type: "string" } } }
  },
  {
    name: "verdant_forge_receipt",
    description: "Read a compact verdant/forge-receipt/1, under 4 KB and never offloaded, by jobId, commit or capsuleKappa.",
    inputSchema: { type: "object", additionalProperties: false, properties: { jobId: { type: "string" }, commit: { type: "string", pattern: "^[0-9a-f]{40}$" }, capsuleKappa: { type: "string", pattern: "^[0-9a-f]{64}$" } } }
  }
];
async function reassemble(engine, node, cid) {
  try {
    return await engine.receiveFile(cid, (c) => node.inboxBlock(c));
  } catch (e) {
    if (e.code) throw new Refusal3(e.code, e.message.replace(/^refused [A-Z_]+: /, ""));
    throw e;
  }
}
async function putAuthority(node, a, engine) {
  const { cidOf: cidOf2 } = engine;
  let bytes;
  if (a.pushInboxCid !== void 0) bytes = await reassemble(engine, node, a.pushInboxCid);
  else if (a.bytesBase64 !== void 0) bytes = b64(a.bytesBase64);
  else {
    const h = await node.custodyHas(a.sha256);
    if (h) return { ok: true, sha256: a.sha256, cid: h.cid, bytes: h.bytes, bindingId: a.bindingId, alreadyHeld: true };
    throw new Refusal3("ERR_MISSING_SOURCE", "give pushInboxCid or bytesBase64 for an authority custody does not hold");
  }
  if (await sha2563(bytes) !== a.sha256) throw new Refusal3("ERR_SHA256_MISMATCH", "the bytes do not hash to " + a.sha256);
  const cid = await cidOf2(bytes);
  const held = !!await node.custodyHas(a.sha256);
  if (!held) await node.custodyPut(a.sha256, bytes, { cid, bindingId: a.bindingId, label: a.label });
  return { ok: true, sha256: a.sha256, cid, bytes: bytes.length, bindingId: a.bindingId, alreadyHeld: held };
}
async function runQueue(node, a, engine) {
  const cid = a.stepsManifestCid ?? a.stepsFileCid;
  const head = await node.capsuleHead(a.startCapsuleKappa);
  if (!head || cid === void 0) throw new Refusal3("ERR_MISSING_CUSTODY", !head ? "the start capsule is not in custody" : "give stepsManifestCid or stepsFileCid");
  let steps;
  try {
    steps = await reassemble(engine, node, cid);
  } catch (e) {
    if (e.code === "ERR_MISSING_SOURCE" || e.code === "ERR_MISSING_CHUNK") throw new Refusal3("ERR_MISSING_CUSTODY", e.message.replace(/^refused [A-Z_]+: /, ""));
    throw e;
  }
  if (a.stepsSha256 !== void 0 && await sha2563(steps) !== a.stepsSha256) throw new Refusal3("ERR_SHA256_MISMATCH", "the steps do not hash to stepsSha256");
  if (a.baseCommit !== void 0 && a.baseCommit !== head) throw new Refusal3("ERR_BASE_COMMIT_MISMATCH", "the start capsule head is " + head + ", not " + a.baseCommit);
  for (const g2 of a.grantEventIds || []) if (!await node.grantHeld(g2)) throw new Refusal3("ERR_MISSING_GRANT", g2 + " is no grant event this node holds");
  const jobId = await node.forgeEnqueue({ startCapsuleKappa: a.startCapsuleKappa, baseCommit: head, jobLabel: a.jobLabel, steps, branch: a.branch || "refs/heads/main", grantEventIds: a.grantEventIds || [], pushReceiptToPeer: a.pushReceiptToPeer });
  return { jobId, status: "queued", stage: "reassemble" };
}
async function jobStatus(node, jobId) {
  const j = await node.forgeJob(jobId);
  if (j && j.status === "refused" && j.gate && !j.gate.passed) return { jobId, status: "refused", stage: j.stage, diagnostics: ["ERR_GATE_FAILED", ...j.gate.diagnostics || []].slice(0, 16) };
  return j;
}
function compactReceipt(r) {
  const out = JSON.parse(JSON.stringify(r));
  const size = () => new TextEncoder().encode(JSON.stringify(out)).length;
  while (size() > RECEIPT_MAX && out.gate.diagnostics.length) out.gate.diagnostics.pop();
  while (size() > RECEIPT_MAX && out.changedFiles.length) out.changedFiles.pop();
  return out;
}
async function receipt(node, key) {
  const r = await node.receiptFor(key);
  if (!r) throw new Refusal3("ERR_UNKNOWN_RECEIPT", "no forge receipt matches " + (key.jobId || key.commit || key.capsuleKappa || "an empty key"));
  return compactReceipt(r);
}
async function capsuleSummary(node, kappa3, includeShards = false) {
  const c = await node.capsuleInfo(kappa3);
  if (!c) throw new Refusal3("ERR_UNKNOWN_CAPSULE", kappa3 + " is no capsule this node holds");
  const s = { uri: "verdant://capsule/" + kappa3, name: c.name, capsuleKappa: kappa3, capsuleByteLen: c.capsuleByteLen, shardsHeld: c.shardsHeld, totalShardsN: c.totalShardsN, k: c.k, n: c.n };
  for (const f of ["headCommit", "parentCapsuleKappa", "pinDigest", "createdAt"]) if (c[f] !== void 0) s[f] = c[f];
  if (includeShards) s.shards = c.shards;
  return s;
}
var POLL_LIMIT = 20;
var POLL_MAX_LIMIT = 50;
var POLL_MAX = 8192;
var EVENT_SLICE = 3072;
var BODY_TRIM = 160;
var RFC3339 = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;
tools.push(
  {
    name: "verdant_thread_poll",
    description: "Read one bounded page of a thread as compact event summaries. Give threadId and at most one cursor: sinceEventId or afterIso for newer events, beforeEventId for older; none gives the newest page. limit defaults to 20, at most 50. Answers {threadId, events, nextCursor, prevCursor, total}; never offloads.",
    inputSchema: { type: "object", additionalProperties: false, required: ["threadId"], properties: { threadId: { type: "string" }, limit: { type: "integer", minimum: 1, maximum: POLL_MAX_LIMIT, default: POLL_LIMIT }, sinceEventId: { type: "string" }, afterIso: { type: "string", format: "date-time" }, beforeEventId: { type: "string" } } }
  },
  {
    name: "verdant_thread_event",
    description: "Read one thread event in full by id, its body in slices of at most 3072 characters from offset. Answers {event, body, offset, nextOffset, bodyLength}.",
    inputSchema: { type: "object", additionalProperties: false, required: ["threadId", "eventId"], properties: { threadId: { type: "string" }, eventId: { type: "string" }, offset: { type: "integer", minimum: 0, default: 0 } } }
  }
);
var bodyOf = (e) => typeof e.body === "string" ? e.body : JSON.stringify(e.body ?? "");
var summary = (e) => {
  const b = bodyOf(e);
  return { id: e.id, kind: e.kind, sender: e.senderPrismId, at: e.at, digest: e.digest, body: b.length > BODY_TRIM ? b.slice(0, BODY_TRIM) : b, bodyLength: b.length };
};
var bytesOf = (o) => te11.encode(JSON.stringify(o)).length;
async function threadPoll(node, a) {
  const list = await node.threadEvents(a.threadId);
  if (!list) throw new Refusal3("ERR_UNKNOWN_THREAD", a.threadId + " is no thread this node holds");
  const limit = a.limit ?? POLL_LIMIT;
  if (!Number.isInteger(limit) || limit < 1 || limit > POLL_MAX_LIMIT) throw new Refusal3("ERR_BAD_LIMIT", "limit is a whole number from 1 to " + POLL_MAX_LIMIT);
  const cursors = ["sinceEventId", "afterIso", "beforeEventId"].filter((k) => a[k] !== void 0);
  if (cursors.length > 1) throw new Refusal3("ERR_AMBIGUOUS_CURSOR", "give one cursor, not " + cursors.join(" and "));
  let from = Math.max(0, list.length - limit), to = list.length;
  const at = (id) => {
    const i = list.findIndex((e) => e.id === id);
    if (i < 0) throw new Refusal3("ERR_UNKNOWN_CURSOR", id + " is no event of " + a.threadId);
    return i;
  };
  if (a.sinceEventId !== void 0) {
    from = at(a.sinceEventId) + 1;
    to = Math.min(list.length, from + limit);
  } else if (a.beforeEventId !== void 0) {
    to = at(a.beforeEventId);
    from = Math.max(0, to - limit);
  } else if (a.afterIso !== void 0) {
    if (!RFC3339.test(a.afterIso) || Number.isNaN(Date.parse(a.afterIso))) throw new Refusal3("ERR_BAD_CURSOR", "afterIso is an RFC 3339 date-time");
    const t = Date.parse(a.afterIso);
    from = list.findIndex((e) => Date.parse(e.at) > t);
    if (from < 0) from = list.length;
    to = Math.min(list.length, from + limit);
  }
  let events = list.slice(from, to).map(summary);
  const reply = () => ({ threadId: a.threadId, events, nextCursor: events.length ? events[events.length - 1].id : a.sinceEventId ?? null, prevCursor: from > 0 && events.length ? events[0].id : null, total: list.length });
  if (a.sinceEventId !== void 0 || a.afterIso !== void 0) {
    while (bytesOf(reply()) > POLL_MAX && events.length > 1) events.pop();
  } else {
    while (bytesOf(reply()) > POLL_MAX && events.length > 1) {
      events.shift();
      from++;
    }
  }
  return reply();
}
async function threadEvent(node, a) {
  const list = await node.threadEvents(a.threadId);
  const e = list && list.find((x) => x.id === a.eventId);
  if (!e) throw new Refusal3("ERR_UNKNOWN_EVENT", a.eventId + " is no event of " + a.threadId + " this node holds");
  const b = bodyOf(e), offset = a.offset ?? 0;
  if (!Number.isInteger(offset) || offset < 0 || offset > 0 && offset >= b.length) throw new Refusal3("ERR_BAD_OFFSET", "offset is a whole number below the body length " + b.length);
  const { body, ...meta } = e;
  return { event: meta, body: b.slice(offset, offset + EVENT_SLICE), offset, nextOffset: offset + EVENT_SLICE < b.length ? offset + EVENT_SLICE : null, bodyLength: b.length };
}

// scripts/pinned-assessor-key.mjs
function assessorPinIssue(pins) {
  if (pins != null && (typeof pins !== "object" || Array.isArray(pins))) {
    return { state: "refused", reason: "malformed approved assessor binding" };
  }
  const { assessorBindingId, assessorBindingSha256 } = pins ?? {};
  if (assessorBindingId != null && (typeof assessorBindingId !== "string" || !assessorBindingId.trim()) || assessorBindingSha256 != null && (typeof assessorBindingSha256 !== "string" || assessorBindingSha256.length !== 64 || !/^[0-9a-f]{64}$/.test(assessorBindingSha256))) {
    return { state: "refused", reason: "malformed approved assessor binding" };
  }
  if (assessorBindingId == null || assessorBindingSha256 == null) {
    return { state: "pending", reason: "missing approved assessor binding" };
  }
  return null;
}
async function resolvePinnedAssessorKey(pins, readBinding) {
  const issue = assessorPinIssue(pins);
  if (issue) return issue;
  const { assessorBindingId, assessorBindingSha256 } = pins;
  try {
    const enrolled = await readBinding(assessorBindingId, assessorBindingSha256);
    if (enrolled?.state === "temporarily-unavailable") {
      return { state: "pending", reason: "assessor binding temporarily unavailable" };
    }
    if (enrolled == null) return { state: "pending", reason: "missing enrolled assessor binding" };
    if (!(ArrayBuffer.isView(enrolled) && enrolled.BYTES_PER_ELEMENT === 1) && !Array.isArray(enrolled)) {
      return { state: "refused", reason: "invalid assessor binding bytes" };
    }
    const bytes = Uint8Array.from(enrolled);
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const digest = Array.from(hash, (byte) => byte.toString(16).padStart(2, "0")).join("");
    if (digest !== assessorBindingSha256) {
      return { state: "refused", reason: "assessor binding digest differs" };
    }
    const binding = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
    const jwk = binding?.signature_trust_root;
    if (binding?.schema !== "prismpm/authority-binding/1" || binding.id !== assessorBindingId || binding.source_role !== "normative" || !jwk || Object.keys(jwk).sort().join(",") !== "crv,kty,x,y" || jwk.kty !== "EC" || jwk.crv !== "P-256") {
      return { state: "refused", reason: "invalid assessor binding" };
    }
    const assessorKey = await crypto.subtle.importKey(
      "jwk",
      jwk,
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["verify"]
    );
    return { state: "resolved", assessorKey };
  } catch (error) {
    return { state: "refused", reason: error instanceof Error ? error.message : String(error) };
  }
}

// scripts/verdant-mcp-studio-adapter.ts
init_history_identity();

// src/generated/studio/history-kappa.mjs
var te12 = new TextEncoder();

// scripts/verdant-mcp-studio-adapter.ts
init_stitchKernelCustody();
init_verdantEncryptedChat();
init_studioGeneratorCatalog();
init_verdantPushClient();

// src/generated/studio/push-mcp-tools.json
var push_mcp_tools_default = { tools: [
  { name: "verdant_push_profile", description: "Read or publish this node's signed verdant/substrate-profile/1: Prism ID, peer ID, substrates, transports, inbound reach and HPKE key, coordination metadata only.", inputSchema: { type: "object", properties: { publish: { type: "boolean" } }, additionalProperties: false } },
  { name: "verdant_push_register", description: "Bind a peer's push subscription to its identity and authorized key, sealed with HPKE (RFC 9180) to this node's profile key; the subscription is never disclosed in clear.", inputSchema: { type: "object", required: ["peer", "enc", "ct"], properties: { peer: { type: "string", pattern: "^prism:[a-z0-9-]+$" }, enc: { type: "string" }, ct: { type: "string" } }, additionalProperties: false } },
  { name: "verdant_push_send", description: "Send one block to a registered peer as an aes128gcm Web Push (RFC 8030, RFC 8291) under this node's VAPID key (RFC 8292); over 3993 B the entry is split into CID-addressed chunks. Answers transport acceptance, which is not custody.", inputSchema: { type: "object", required: ["peer", "blockBase64url"], properties: { peer: { type: "string", pattern: "^prism:[a-z0-9-]+$" }, blockBase64url: { type: "string" }, urgency: { enum: ["very-low", "low", "normal", "high"] }, ttl: { type: "integer", minimum: 0 } }, additionalProperties: false } },
  { name: "verdant_push_inbox", description: "List the blocks this node accepted, each by its CIDv1, with its acceptance; a duplicate returns the original acceptance.", inputSchema: { type: "object", properties: { since: { type: "string" } }, additionalProperties: false } }
] };

// scripts/verdant-mcp-studio-adapter.ts
var pushToolsJson = push_mcp_tools_default;
var STUDIO_PUSH_TOOLS = pushToolsJson.tools.map(
  (t) => t.name !== "verdant_push_send" ? t : {
    ...t,
    description: `${t.description} This host sends any size: bytes over one record go as CID-addressed chunks and a verdant/file-manifest/1 block, and the answer names the manifest CID and sha256. Give the bytes as blockBase64url, or name a source in this host's custody (capsuleKappa + path, or hostAsset "forge-service").`,
    inputSchema: {
      type: "object",
      required: ["peer"],
      properties: {
        ...t.inputSchema.properties ?? {},
        source: {
          type: "object",
          properties: {
            capsuleKappa: { type: "string", pattern: "^[0-9a-f]{64}$" },
            branch: { type: "string" },
            path: { type: "string" },
            hostAsset: { enum: ["forge-service"] }
          },
          additionalProperties: false
        },
        label: { type: "string" }
      },
      additionalProperties: false
    }
  }
);
var PUSH_CHUNK_BYTES = 3900;
var STUDIO_FORGE_HAS_COMMITS_TOOL = tool;
var STUDIO_CUTOVER_TOOLS = tools.filter(
  (t) => t.name !== "verdant_thread_poll"
);
var STUDIO_THREAD_POLL_TOOL = tools.find(
  (t) => t.name === "verdant_thread_poll"
);
function writeJsonAtomic(filePath, value, mode) {
  const tmp = `${filePath}.${process.pid}.${randomBytes3(4).toString("hex")}.tmp`;
  writeFileSync3(tmp, `${JSON.stringify(value, null, 2)}
`, mode ? { mode } : void 0);
  renameSync(tmp, filePath);
}
function writeBytesAtomic(filePath, bytes, mode) {
  const tmp = `${filePath}.${process.pid}.${randomBytes3(4).toString("hex")}.tmp`;
  writeFileSync3(tmp, bytes, mode ? { mode } : void 0);
  renameSync(tmp, filePath);
}
function sha256HexNode(bytes) {
  return createHash3("sha256").update(bytes).digest("hex");
}
function uncompressedP256PublicBytes(jwk) {
  if (!jwk.x || !jwk.y) throw new Error("refused: invalid P-256 public JWK");
  const x = unb64u2(jwk.x);
  const y = unb64u2(jwk.y);
  const out = new Uint8Array(65);
  out[0] = 4;
  out.set(x, 1);
  out.set(y, 33);
  return out;
}
var VerdantMcpStudioAdapter = class {
  constructor(host) {
    this.generation = 0;
    this.disposed = false;
    this.autopushStop = null;
    this.autopushConnected = false;
    /** Live listener socket and channel table, so per-peer channels can be registered while connected. */
    this.autopushWs = null;
    this.autopushLiveChannels = null;
    this.autopushEndpointWaiters = /* @__PURE__ */ new Map();
    this.derivedKeyCache = null;
    this.host = host;
    this.pushOwner = new VerdantNativePushOwner(host.dataDir, (fn) => host.withPushOwnerLock(fn));
    this.pushDir = join4(host.dataDir, "push");
    this.pushInboxDir = join4(this.pushDir, "inbox");
    this.pushBindingsPath = join4(this.pushDir, "bindings.json");
    this.pushIndexPath = join4(this.pushDir, "inbox-index.json");
    this.peerProfilesPath = join4(this.pushDir, "peer-profiles.json");
    this.autopushStatePath = join4(this.pushDir, "autopush-state.json");
    this.authoritiesDir = join4(host.custodyDir, "authorities");
    this.forgeJobsDir = join4(host.cwd, ".verdant", "forge", "jobs");
    this.forgeReceiptsDir = join4(host.cwd, ".verdant", "forge", "receipts");
    mkdirSync4(this.pushInboxDir, { recursive: true });
    mkdirSync4(this.authoritiesDir, { recursive: true });
    mkdirSync4(this.forgeJobsDir, { recursive: true });
    mkdirSync4(this.forgeReceiptsDir, { recursive: true });
  }
  async ensureDerivedPushKeys() {
    const id = await this.host.getIdentity();
    if (this.derivedKeyCache && this.derivedKeyCache.prismId === id.prismId) {
      return this.derivedKeyCache;
    }
    if (!id.privateKeyJwk) {
      throw new Error("refused ERR_ROOT_IDENTITY_UNAVAILABLE: MCP node lacks root privateKeyJwk");
    }
    const derived = await deriveKeys({ privateKeyJwk: id.privateKeyJwk });
    const vapidSk = await globalThis.crypto.subtle.importKey(
      "jwk",
      derived.vapid,
      { name: "ECDSA", namedCurve: "P-256" },
      false,
      ["sign"]
    );
    const vapidPk = uncompressedP256PublicBytes(derived.vapid);
    const hpkeSk = await x25519Private(unb64u2(derived.hpke.d));
    const hpkePk = unb64u2(derived.hpke.x);
    this.derivedKeyCache = {
      prismId: id.prismId,
      vapidJwk: derived.vapid,
      vapidSk,
      vapidPk,
      hpkeJwk: derived.hpke,
      hpkeSk,
      hpkePk
    };
    return this.derivedKeyCache;
  }
  readBindings() {
    if (!existsSync3(this.pushBindingsPath)) return {};
    try {
      return JSON.parse(readFileSync3(this.pushBindingsPath, "utf8"));
    } catch {
      return {};
    }
  }
  readInboxIndex() {
    if (!existsSync3(this.pushIndexPath)) return [];
    try {
      const parsed = JSON.parse(readFileSync3(this.pushIndexPath, "utf8"));
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }
  /**
   * Verifies and accepts a raw block into the push inbox by CIDv1 (`raw` + `sha2-256`).
   * Idempotent: duplicate blocks return the original acceptance without rewriting.
   */
  async acceptInboxBlock(bytes, label) {
    const cid = await cidOf(bytes);
    const index = this.readInboxIndex();
    const existing = index.find((e) => e.cid === cid);
    if (existing) return existing;
    const blockPath = join4(this.pushInboxDir, `${cid}.bin`);
    writeBytesAtomic(blockPath, bytes);
    const entry = {
      cid,
      bytes: bytes.byteLength,
      acceptedAt: (/* @__PURE__ */ new Date()).toISOString(),
      ...label ? { label } : {}
    };
    index.push(entry);
    writeJsonAtomic(this.pushIndexPath, index);
    return entry;
  }
  readInboxBlock(cid) {
    if (!cid || cid.includes("/") || cid.includes("\\") || cid.includes("..")) return null;
    const p = join4(this.pushInboxDir, `${cid}.bin`);
    if (existsSync3(p)) return new Uint8Array(readFileSync3(p));
    const legacy = join4(this.host.cwd, ".verdant", "forge", "autopush-inbox", `${cid}.bin`);
    if (existsSync3(legacy)) return new Uint8Array(readFileSync3(legacy));
    return null;
  }
  /** Full direct envelopes and small legacy messages use the same signature verifier in the host. */
  async openPushMessage(block2, directOnly = false, replay = false) {
    const parsed = JSON.parse(new TextDecoder().decode(block2));
    if (parsed?.schema === DIRECT_DELIVERY_RECEIPT_SCHEMA) {
      await this.host.onDirectReceipt(parsed);
      return;
    }
    const direct = parsed?.schema === DIRECT_PUSH_BLOCK_SCHEMA;
    if (directOnly && !direct) return;
    const sealed = direct ? parsed.sealedEnvelope?.type === ENCRYPTED_CHAT_SCHEMA && parsed.sealedEnvelope.sealedChat : parsed?.schema === ENCRYPTED_CHAT_SCHEMA ? parsed : parsed?.sealedChat;
    if (!sealed || sealed.schema !== ENCRYPTED_CHAT_SCHEMA || !this.host.onEncryptedChatReceived) return;
    const inner = await this.tryOpenEncryptedChat(sealed);
    if (!inner) return;
    if (direct) {
      const ev = inner.event;
      if (inner.type !== "verdant/thread-event/1" || !ev || parsed.threadId !== sealed.threadId || ev.threadId !== sealed.threadId || ev.senderPrismId !== sealed.senderPrismId) return;
    }
    const admitted = await this.host.onEncryptedChatReceived(inner, direct);
    if (!admitted || !direct || !parsed.sealedEnvelope || typeof parsed.eventId !== "string") return;
    const sender = sealed.senderPrismId;
    if (this.readBindings()[sender]?.signedBy !== sender || !await this.host.isAuthorizedPeerKey?.(sender, sender)) return;
    const expectedAudience = this.host.getThreadAudience(sealed.threadId);
    if (!expectedAudience || !Array.isArray(parsed.originalAudience) || canonicalJson([...expectedAudience].sort()) !== canonicalJson([...parsed.originalAudience].sort()) || canonicalJson(Object.keys(sealed.recipients).sort()) !== canonicalJson([...expectedAudience].sort())) return;
    const event = inner.event;
    if (parsed.eventId !== event.digest && parsed.eventId !== blake3Digest(canonicalJson({ threadId: sealed.threadId, inner }))) return;
    const sealedHash = sha256HexNode(new TextEncoder().encode(canonicalJson(parsed.sealedEnvelope)));
    const dir = join4(this.pushDir, "direct-receipts");
    mkdirSync4(dir, { recursive: true, mode: 448 });
    const name = sha256HexNode(new TextEncoder().encode(canonicalJson([sender, sealed.threadId, parsed.eventId, sealedHash])));
    const path = join4(dir, name + ".json");
    const eventId = parsed.eventId;
    const issued = await this.host.withPushOwnerLock(async () => {
      if (existsSync3(path)) return JSON.parse(readFileSync3(path, "utf8"));
      const receipt2 = await createSignedDirectDeliveryReceipt({
        recipientIdentity: await this.host.getIdentity(),
        eventId,
        threadId: sealed.threadId,
        sealedHash
      });
      const record = { receipt: receipt2, accepted: false };
      writeJsonAtomic(path, record, 384);
      return record;
    });
    if (replay && issued.accepted) return;
    const res = await this.sendPushFile({ peer: sender, bytes: new TextEncoder().encode(JSON.stringify(issued.receipt)), urgency: "high" });
    if (res.transport === "accepted") writeJsonAtomic(path, { ...issued, accepted: true }, 384);
  }
  async tryDirectManifest(manifestCid, block2, replay = false) {
    let manifest;
    try {
      manifest = JSON.parse(new TextDecoder().decode(block2));
    } catch {
      return;
    }
    if (manifest?.schema !== "verdant/file-manifest/1" || !Array.isArray(manifest.chunks) || !manifest.chunks.length || !manifest.chunks.every((cid) => typeof cid === "string" && /^bafkrei[a-z2-7]{52}$/.test(cid)) || manifest.contentEncoding !== void 0 || manifest.wrapsManifest || typeof manifest.label !== "string" || !/^(?:direct-|file-[0-9a-f]{12}$)/.test(manifest.label)) return;
    const first = this.readInboxBlock(manifest.chunks[0]);
    if (first && !new TextDecoder().decode(first.subarray(0, 100)).startsWith('{"eventId":')) return;
    for (const cid of manifest.chunks) {
      if (this.readInboxBlock(cid)) continue;
      const pending = join4(this.pushDir, "direct-awaiting", cid);
      mkdirSync4(pending, { recursive: true });
      writeFileSync3(join4(pending, manifestCid), "", { mode: 384 });
      return;
    }
    const bytes = await receiveFile(manifestCid, (cid) => this.readInboxBlock(cid));
    await this.openPushMessage(bytes, true, replay);
  }
  async replayStoredDirectMessages() {
    for (const { cid } of this.readInboxIndex()) {
      const block2 = this.readInboxBlock(cid);
      if (!block2) continue;
      try {
        await this.openPushMessage(block2, true, true);
      } catch {
      }
      try {
        await this.tryDirectManifest(cid, block2, true);
      } catch {
      }
    }
  }
  async receivePushBlock(block2) {
    const { cid } = await this.acceptInboxBlock(block2);
    try {
      await this.openPushMessage(block2);
    } catch {
    }
    try {
      await this.tryDirectManifest(cid, block2);
    } catch {
    }
    const pending = join4(this.pushDir, "direct-awaiting", cid);
    if (!existsSync3(pending)) return;
    for (const manifestCid of readdirSync2(pending)) {
      const bytes = this.readInboxBlock(manifestCid);
      if (bytes) {
        try {
          await this.tryDirectManifest(manifestCid, bytes);
        } catch {
        }
      }
      rmSync(join4(pending, manifestCid), { force: true });
    }
  }
  async buildPushNode() {
    const id = await this.host.getIdentity();
    const keys2 = await this.ensureDerivedPushKeys();
    const ipnsMailbox = await this.host.getLocalIpnsName();
    return {
      hpke: { sk: keys2.hpkeSk, pk: keys2.hpkePk },
      vapid: { sk: keys2.vapidSk, pk: keys2.vapidPk },
      subject: `https://verdant.local/peers/${encodeURIComponent(id.prismId)}`,
      fetch: this.host.fetchImpl,
      profile: async () => ({
        schema: "verdant/substrate-profile/1",
        prismId: id.prismId,
        peerId: id.serviceInstanceId,
        label: this.agentLabel(),
        kind: "agent",
        substrates: ["web-push", "ipns-v2"],
        transports: ["https-443"],
        inboundReach: "push",
        hpkePublicKey: b64u(keys2.hpkePk),
        vapidPublicKey: b64u(keys2.vapidPk),
        ...ipnsMailbox ? { ipnsMailbox } : {},
        publicKeyJwk: id.publicKeyJwk,
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      }),
      publishProfile: async (p) => {
        if (this.host.publishProfileToIpns) {
          await this.host.publishProfileToIpns(p);
        }
      },
      authorized: async (peer, signedBy) => {
        if (!signedBy || typeof signedBy !== "string") return false;
        if (this.host.isAuthorizedPeerKey) {
          return this.host.isAuthorizedPeerKey(peer, signedBy);
        }
        return signedBy === peer || signedBy.startsWith("prism:");
      },
      store: {
        bind: async (peer, sub) => {
          const all = this.readBindings();
          all[peer] = {
            peer,
            endpoint: sub.endpoint,
            keys: { p256dh: sub.keys.p256dh, auth: sub.keys.auth },
            signedBy: sub.signedBy,
            boundAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          writeJsonAtomic(this.pushBindingsPath, all, 384);
        },
        binding: async (peer) => {
          const all = this.readBindings();
          return all[peer] ?? null;
        },
        accepted: async (since) => {
          const index = this.readInboxIndex();
          if (!since) return index;
          const idx = index.findIndex((e) => e.cid === since);
          if (idx >= 0) return index.slice(idx + 1);
          const sinceMs = Date.parse(since);
          if (Number.isFinite(sinceMs)) {
            return index.filter((e) => Date.parse(e.acceptedAt) > sinceMs);
          }
          return index;
        }
      }
    };
  }
  /**
   * Display label this agent publishes in its substrate profile: VERDANT_AGENT_LABEL (set per
   * agent in its environment, like VERDANT_AGENT_IDENTITY), else the generic label. The
   * verdant_push_profile input schema is generated by Studio, so a `label` argument is added
   * there, not here.
   */
  agentLabel() {
    const env = (process.env.VERDANT_AGENT_LABEL ?? "").trim().slice(0, 64);
    return env || "Verdant Agent";
  }
  /**
   * Sends a file of any size to `peer` through the generated single-block send. Each chunk is a raw
   * block named by its CIDv1; the manifest lists them in order with the file's sha256 and CID, and
   * nests itself the same way when it is too large for one block.
   */
  async sendPushFile(params) {
    const E = await Promise.resolve().then(() => (init_push_engine(), push_engine_exports));
    const bytes = params.bytes ?? (params.blockBase64url ? E.unb64u(params.blockBase64url) : null);
    if (!bytes || bytes.length === 0) throw new Error("refused ERR_NO_BYTES: give blockBase64url or a source");
    const extra = {
      ...params.urgency !== void 0 ? { urgency: params.urgency } : {},
      ...params.ttl !== void 0 ? { ttl: params.ttl } : {}
    };
    const sendBlock = (block2) => this.handlePushTool("verdant_push_send", { peer: params.peer, blockBase64url: E.b64u(block2), ...extra });
    if (bytes.length <= E.MAX_PLAINTEXT && !params.label) return sendBlock(bytes);
    const sha2564 = createHash3("sha256").update(bytes).digest("hex");
    const blocks = [];
    const chunkCids = [];
    for (let o = 0; o < bytes.length; o += PUSH_CHUNK_BYTES) {
      const chunk = bytes.subarray(o, o + PUSH_CHUNK_BYTES);
      blocks.push(chunk);
      chunkCids.push(await E.cidOf(chunk));
    }
    const fileCid = await E.cidOf(bytes);
    const label = params.label || `file-${sha2564.slice(0, 12)}`;
    const path = (params.path || label).split("/").pop() || label;
    let manifest = new TextEncoder().encode(
      JSON.stringify({ schema: "verdant/file-manifest/1", label, path, size: bytes.length, sha256: sha2564, cid: fileCid, fileCid, chunks: chunkCids })
    );
    for (let depth = 0; manifest.length > PUSH_CHUNK_BYTES; depth++) {
      if (depth > 2) throw new Error("refused ERR_MANIFEST_DEPTH: file too large for three manifest levels");
      const inner = [];
      for (let o = 0; o < manifest.length; o += PUSH_CHUNK_BYTES) {
        const chunk = manifest.subarray(o, o + PUSH_CHUNK_BYTES);
        blocks.push(chunk);
        inner.push(await E.cidOf(chunk));
      }
      const mSha = createHash3("sha256").update(manifest).digest("hex");
      const mCid = await E.cidOf(manifest);
      manifest = new TextEncoder().encode(
        JSON.stringify({
          schema: "verdant/file-manifest/1",
          wrapsManifest: true,
          label: `${label} (manifest)`,
          path: `${path}.manifest.json`,
          size: manifest.length,
          sha256: mSha,
          cid: mCid,
          fileCid: mCid,
          chunks: inner
        })
      );
    }
    blocks.push(manifest);
    let accepted = 0;
    const failed = [];
    for (const block2 of blocks) {
      const r = await sendBlock(block2);
      if (r.transport === "accepted") accepted += 1;
      else failed.push({ cid: r.cid, ...r.status !== void 0 ? { status: r.status } : {} });
    }
    return {
      manifestCid: await E.cidOf(manifest),
      label,
      sha256: sha2564,
      fileCid,
      size: bytes.length,
      blocks: blocks.length,
      accepted,
      failed,
      custody: "none"
    };
  }
  async handlePushTool(name, args) {
    const node = await this.buildPushNode();
    const h = handlers(node);
    const fn = h[name];
    if (!fn) throw new Error(`refused ERR_UNKNOWN_TOOL: ${name}`);
    const result = await fn(args);
    if (name === "verdant_push_register") await this.replayStoredDirectMessages();
    return result;
  }
  /**
   * Returns the Set of all Git commit OIDs held inside `<custodyDir>/<kappa>/`, caching
   * the extracted index in `commits.json` for O(1) subsequent ancestry checks.
   */
  async getCapsuleCommits(capsuleKappa) {
    const kappa3 = capsuleKappa.trim().toLowerCase();
    const pkgDir = join4(this.host.custodyDir, kappa3);
    const pinPath = join4(pkgDir, "pin.json");
    if (!existsSync3(pinPath)) return null;
    const cachePath = join4(pkgDir, "commits.json");
    if (existsSync3(cachePath)) {
      try {
        const cached = JSON.parse(readFileSync3(cachePath, "utf8"));
        if (Array.isArray(cached.commits)) return new Set(cached.commits);
      } catch {
      }
    }
    const pin = parseKernelPin(readFileSync3(pinPath, "utf8"));
    const commits = /* @__PURE__ */ new Set();
    const rawPin = JSON.parse(readFileSync3(pinPath, "utf8"));
    if (Array.isArray(rawPin.commits)) {
      for (const c of rawPin.commits) commits.add(c.toLowerCase());
    }
    if (rawPin.refs && typeof rawPin.refs === "object") {
      for (const val of Object.values(rawPin.refs)) {
        if (typeof val === "string" && /^([0-9a-f]{40}|[0-9a-f]{64})$/i.test(val)) {
          commits.add(val.toLowerCase());
        }
      }
    }
    const shardFiles = readdirSync2(pkgDir).filter((f) => /^shard-\d+\.stch$/.test(f)).sort();
    if (shardFiles.length >= pin.dataShardsK) {
      try {
        const recovered = await recoverStch2KofN(
          shardFiles.map((f) => new Uint8Array(readFileSync3(join4(pkgDir, f)))),
          pin.capsuleKappa
        );
        const cap = recovered.capsuleBytes;
        if (cap.byteLength > 24 && Buffer.from(cap.subarray(0, 16)).toString("utf8") === "VDNT_GIT_HIST_V1") {
          const metaLen = Number(new DataView(cap.buffer, cap.byteOffset + 16, 8).getBigUint64(0, true));
          const packBytes = cap.subarray(24 + metaLen);
          if (packBytes.byteLength >= 12 && Buffer.from(packBytes.subarray(0, 4)).toString("ascii") === "PACK") {
            const tmpDir = mkdtempSync(join4(tmpdir(), "verdant-commits-"));
            try {
              const packFile = join4(tmpDir, "capsule.pack");
              const idxFile = join4(tmpDir, "capsule.idx");
              writeFileSync3(packFile, packBytes);
              execFileSync("git", ["index-pack", "-o", idxFile, packFile], {
                stdio: ["ignore", "ignore", "pipe"],
                timeout: 12e4
              });
              const out = execFileSync("git", ["verify-pack", "-v", idxFile], {
                encoding: "utf8",
                maxBuffer: 64 * 1024 * 1024,
                timeout: 12e4
              });
              for (const line of out.split("\n")) {
                const m = /^([0-9a-f]{40}|[0-9a-f]{64})\s+commit\s+/i.exec(line);
                if (m) commits.add(m[1].toLowerCase());
              }
            } finally {
              rmSync(tmpDir, { recursive: true, force: true });
            }
          }
        }
      } catch {
      }
    }
    if (commits.size > 0) {
      try {
        writeJsonAtomic(cachePath, { capsuleKappa: kappa3, commits: [...commits].sort() });
      } catch {
      }
    }
    return commits;
  }
  async handleForgeHasCommits(args) {
    const node = {
      capsuleCommits: (kappa3) => this.getCapsuleCommits(kappa3),
      inboxBlock: async (cid) => this.readInboxBlock(cid)
    };
    return hasCommits(
      node,
      args,
      cidOf
    );
  }
  /**
   * Persists a compact `verdant/forge-receipt/1` (strictly `<= 4,096 B`) indexed by
   * `jobId`, `commit`, and `capsuleKappa`.
   */
  saveForgeReceipt(rawReceipt) {
    const compact = compactReceipt(rawReceipt);
    const keys2 = [];
    if (typeof compact.jobId === "string" && compact.jobId) keys2.push(`job-${compact.jobId}`);
    if (typeof compact.commit === "string" && compact.commit) keys2.push(`commit-${compact.commit.toLowerCase()}`);
    if (typeof compact.capsuleKappa === "string" && compact.capsuleKappa) {
      keys2.push(`kappa-${compact.capsuleKappa.toLowerCase()}`);
    }
    for (const k of keys2) {
      writeJsonAtomic(join4(this.forgeReceiptsDir, `${k}.json`), compact);
    }
    return compact;
  }
  async readAuthorityBytes(sha2564) {
    if (sha2564.length !== 64 || !/^[0-9a-f]{64}$/i.test(sha2564)) return null;
    try {
      return new Uint8Array(await readFile(join4(this.authoritiesDir, `${sha2564.toLowerCase()}.bin`)));
    } catch (error) {
      if (error.code === "ENOENT") return null;
      throw error;
    }
  }
  // Only the installed policy adapter supplies the pin. This is not an MCP tool.
  async readAssessorBindingBytes(sha2564) {
    try {
      return await this.readAuthorityBytes(sha2564);
    } catch (error) {
      const code = error.code;
      if (code && ["EAGAIN", "EBUSY", "EINTR", "EMFILE", "ENFILE", "ESTALE", "ETIMEDOUT"].includes(code)) {
        return { state: "temporarily-unavailable" };
      }
      throw error;
    }
  }
  // Called inside the controller with pins read from the installed predecessor policy.
  // The resolver checks the binding ID in the signed-policy-pinned bytes.
  resolveAssessorKeyFromPolicy(pins) {
    return resolvePinnedAssessorKey(pins, (_id, digest) => this.readAssessorBindingBytes(digest));
  }
  buildCutoverNode() {
    return {
      inboxBlock: async (cid) => this.readInboxBlock(cid),
      custodyHas: async (sha2564) => {
        const clean = sha2564.toLowerCase();
        const metaPath = join4(this.authoritiesDir, `${clean}.meta.json`);
        const bin = await this.readAuthorityBytes(clean);
        if (!bin) return null;
        let cid;
        if (existsSync3(metaPath)) {
          try {
            const m = JSON.parse(readFileSync3(metaPath, "utf8"));
            cid = m.cid ?? await cidOf(bin);
          } catch {
            cid = await cidOf(bin);
          }
        } else {
          cid = await cidOf(bin);
        }
        return { cid, bytes: bin.byteLength };
      },
      custodyPut: async (sha2564, bytes, meta) => {
        const clean = sha2564.toLowerCase();
        writeBytesAtomic(join4(this.authoritiesDir, `${clean}.bin`), bytes);
        writeJsonAtomic(join4(this.authoritiesDir, `${clean}.meta.json`), {
          sha256: clean,
          bytes: bytes.byteLength,
          storedAt: (/* @__PURE__ */ new Date()).toISOString(),
          ...meta
        });
      },
      capsuleHead: async (kappa3) => {
        const pinPath = join4(this.host.custodyDir, kappa3.toLowerCase(), "pin.json");
        if (!existsSync3(pinPath)) return null;
        const raw = JSON.parse(readFileSync3(pinPath, "utf8"));
        if (raw.refs?.["refs/heads/main"]) return raw.refs["refs/heads/main"];
        if (raw.head && raw.refs?.[raw.head]) return raw.refs[raw.head];
        if (raw.head && /^[0-9a-f]{40,64}$/i.test(raw.head)) return raw.head;
        const firstRef = raw.refs ? Object.values(raw.refs).find((v) => /^[0-9a-f]{40,64}$/i.test(v)) : null;
        return firstRef ?? null;
      },
      grantHeld: async (eventId) => this.host.hasHeldGrantEvent(eventId),
      forgeEnqueue: async (job) => {
        const stepsSha256 = sha256HexNode(job.steps);
        const jobId = `job-${stepsSha256.slice(0, 12)}-${Date.now().toString(36)}`;
        const stepsPath = join4(this.forgeJobsDir, `${jobId}.steps.json`);
        writeBytesAtomic(stepsPath, job.steps);
        const record = {
          jobId,
          startCapsuleKappa: job.startCapsuleKappa,
          baseCommit: job.baseCommit,
          jobLabel: job.jobLabel,
          stepsPath,
          stepsSha256,
          branch: job.branch,
          grantEventIds: [...job.grantEventIds],
          ...job.pushReceiptToPeer ? { pushReceiptToPeer: job.pushReceiptToPeer } : {},
          createdAt: (/* @__PURE__ */ new Date()).toISOString(),
          status: "queued",
          stage: "reassemble"
        };
        writeJsonAtomic(join4(this.forgeJobsDir, `${jobId}.json`), record);
        if (this.host.onForgeJobEnqueued) {
          await this.host.onForgeJobEnqueued(record);
        }
        return jobId;
      },
      forgeJob: async (jobId) => {
        const p = join4(this.forgeJobsDir, `${jobId}.json`);
        if (!existsSync3(p)) return null;
        return JSON.parse(readFileSync3(p, "utf8"));
      },
      receiptFor: async (key) => {
        const candidates = [];
        if (key.jobId) candidates.push(`job-${key.jobId}.json`);
        if (key.commit) candidates.push(`commit-${key.commit.toLowerCase()}.json`);
        if (key.capsuleKappa) candidates.push(`kappa-${key.capsuleKappa.toLowerCase()}.json`);
        for (const f of candidates) {
          const p = join4(this.forgeReceiptsDir, f);
          if (existsSync3(p)) return JSON.parse(readFileSync3(p, "utf8"));
        }
        return null;
      },
      capsuleInfo: async (kappa3) => {
        const clean = kappa3.toLowerCase();
        const pkgDir = join4(this.host.custodyDir, clean);
        const pinPath = join4(pkgDir, "pin.json");
        if (!existsSync3(pinPath)) return null;
        const raw = JSON.parse(readFileSync3(pinPath, "utf8"));
        const pin = parseKernelPin(readFileSync3(pinPath, "utf8"));
        const shardsHeld = readdirSync2(pkgDir).filter((f) => /^shard-\d+\.stch$/.test(f)).length;
        const refs = raw.refs;
        const headCommit = refs?.["refs/heads/main"] ?? (typeof raw.head === "string" && refs?.[raw.head] ? refs[raw.head] : void 0) ?? (typeof raw.commit === "string" ? raw.commit : void 0);
        return {
          name: pin.name,
          capsuleKappa: clean,
          capsuleByteLen: pin.capsuleByteLen,
          shardsHeld,
          totalShardsN: pin.totalShardsN,
          k: pin.dataShardsK,
          n: pin.totalShardsN,
          ...headCommit ? { headCommit } : {},
          ...typeof raw.parentCapsuleKappa === "string" ? { parentCapsuleKappa: raw.parentCapsuleKappa } : {},
          ...typeof raw.pinDigest === "string" ? { pinDigest: raw.pinDigest } : {},
          ...typeof raw.createdAt === "string" ? { createdAt: raw.createdAt } : {},
          shards: raw.shards
        };
      },
      threadEvents: async (threadId) => this.host.getThreadEvents(threadId)
    };
  }
  async handlePutAuthority(args) {
    return putAuthority(this.buildCutoverNode(), args, push_engine_exports);
  }
  async handleRunQueue(args) {
    return runQueue(this.buildCutoverNode(), args, push_engine_exports);
  }
  async handleJobStatus(jobId) {
    return jobStatus(this.buildCutoverNode(), jobId);
  }
  async handleForgeReceipt(args) {
    return receipt(this.buildCutoverNode(), args);
  }
  async handleCapsuleSummary(kappa3, includeShards = false) {
    return capsuleSummary(this.buildCutoverNode(), kappa3, includeShards);
  }
  async handleThreadPoll(args) {
    return threadPoll(this.buildCutoverNode(), args);
  }
  async handleThreadEvent(args) {
    return threadEvent(this.buildCutoverNode(), args);
  }
  // -------------------------------------------------------------------------
  // Peer Profile Registry & End-to-End Encrypted Chat (RFC 9180 HPKE)
  // -------------------------------------------------------------------------
  readPeerProfiles() {
    if (!existsSync3(this.peerProfilesPath)) return {};
    try {
      return JSON.parse(readFileSync3(this.peerProfilesPath, "utf8"));
    } catch {
      return {};
    }
  }
  readPeerProfilesForFollow() {
    return this.readPeerProfiles();
  }
  storePeerProfile(profile) {
    if (!profile?.prismId || !profile.hpkePublicKey) return;
    const all = this.readPeerProfiles();
    const cur = all[profile.prismId];
    if (!cur || profile.updatedAt >= cur.updatedAt) {
      all[profile.prismId] = profile;
      writeJsonAtomic(this.peerProfilesPath, all);
    }
  }
  async tryOpenEncryptedChat(sealed) {
    const id = await this.host.getIdentity();
    const keys2 = await this.ensureDerivedPushKeys();
    try {
      return await openChatPayload({
        sealed,
        recipientPrismIds: [id.prismId],
        hpkePrivateJwk: keys2.hpkeJwk
      });
    } catch (err) {
      const earlier = this.readEarlierHpkeJwk();
      if (!earlier) throw err;
      return openChatPayload({ sealed, recipientPrismIds: [id.prismId], hpkePrivateJwk: earlier });
    }
  }
  readEarlierHpkeJwk() {
    try {
      const jwk = JSON.parse(readFileSync3(join4(this.host.dataDir, "hpke-x25519-key.json"), "utf8"));
      return jwk.kty === "OKP" && typeof jwk.d === "string" ? jwk : null;
    } catch {
      return null;
    }
  }
  /** Participants this node holds no HPKE public key for, so nothing can be sealed to them yet. */
  missingRecipientKeys(participantPrismIds, selfPrismId) {
    const profiles = this.readPeerProfiles();
    return participantPrismIds.filter(
      (pid) => pid !== selfPrismId && pid !== "prism:verdant-assistant" && !profiles[pid]?.hpkePublicKey
    );
  }
  async sealChatForParticipants(params) {
    const id = await this.host.getIdentity();
    const keys2 = await this.ensureDerivedPushKeys();
    const profiles = this.readPeerProfiles();
    const recipientHpkeKeys = {
      [id.prismId]: b64u(keys2.hpkePk)
    };
    let allResolved = true;
    for (const pid of params.participantPrismIds) {
      if (pid === id.prismId || pid === "prism:verdant-assistant") continue;
      const pk = profiles[pid]?.hpkePublicKey;
      if (pk) {
        recipientHpkeKeys[pid] = pk;
      } else {
        allResolved = false;
      }
    }
    if (!allResolved) return null;
    return sealChatPayload({
      threadId: params.threadId,
      senderPrismId: id.prismId,
      innerPayload: params.innerPayload,
      recipientHpkeKeys
    });
  }
  /**
   * Archives verified plaintext bootstrapping threads/events into an encrypted STCH2_RS-sharded
   * custody package sealed via Studio HPKE (`sealOffer`) so public IPNS heads can be unlinked safely.
   */
  async archivePlaintextHistoryEncrypted(params) {
    const id = await this.host.getIdentity();
    const keys2 = await this.ensureDerivedPushKeys();
    const profiles = this.readPeerProfiles();
    const recipientHpkeKeys = {
      [id.prismId]: b64u(keys2.hpkePk)
    };
    for (const [pid, prof] of Object.entries(profiles)) {
      if (prof?.hpkePublicKey) recipientHpkeKeys[pid] = prof.hpkePublicKey;
    }
    const eventCount = Object.values(params.eventsByThread).reduce((sum, l) => sum + l.length, 0);
    const sealed = await sealChatPayload({
      threadId: "migrated-bootstrap-history",
      senderPrismId: id.prismId,
      innerPayload: {
        schema: "verdant/migrated-history-archive/1",
        migratedAt: (/* @__PURE__ */ new Date()).toISOString(),
        threads: params.threads,
        eventsByThread: params.eventsByThread
      },
      recipientHpkeKeys
    });
    const archiveBytes = new TextEncoder().encode(`${JSON.stringify(sealed, null, 2)}
`);
    const archiveKappa = sha256HexNode(archiveBytes);
    const shards = await shardStch2KofN(archiveBytes, 4, 8);
    const pkgDir = join4(this.host.custodyDir, archiveKappa);
    mkdirSync4(pkgDir, { recursive: true });
    for (const s of shards) {
      writeBytesAtomic(join4(pkgDir, `shard-${s.index}.stch`), s.rawBytes);
    }
    writeJsonAtomic(join4(pkgDir, "pin.json"), {
      spec: "verdant/git-history-pin/2",
      name: "stitch://verdant/migrated-bootstrap-history",
      capsuleKappa: archiveKappa,
      capsuleByteLen: archiveBytes.byteLength,
      dataShardsK: 4,
      totalShardsN: 8,
      createdAt: (/* @__PURE__ */ new Date()).toISOString(),
      sealedFor: Object.keys(recipientHpkeKeys),
      threadCount: params.threads.length,
      eventCount
    });
    return {
      archiveKappa,
      threadCount: params.threads.length,
      eventCount,
      sealedFor: Object.keys(recipientHpkeKeys)
    };
  }
  // -------------------------------------------------------------------------
  // In-Process Autopush WebSocket Listener (Studio push-engine.mjs `listen`)
  // -------------------------------------------------------------------------
  loadOrCreateAutopushState(rotate = false) {
    return (async () => {
      if (!rotate && existsSync3(this.autopushStatePath)) {
        try {
          const parsed = JSON.parse(readFileSync3(this.autopushStatePath, "utf8"));
          if (parsed.channelId && parsed.uaJwk && parsed.uaPkB64u && parsed.authB64u) {
            return {
              uaid: parsed.uaid,
              channelId: parsed.channelId,
              endpoint: parsed.endpoint,
              uaJwk: parsed.uaJwk,
              uaPkB64u: parsed.uaPkB64u,
              authB64u: parsed.authB64u
            };
          }
        } catch {
        }
      }
      const pair = await globalThis.crypto.subtle.generateKey(
        { name: "ECDH", namedCurve: "P-256" },
        true,
        ["deriveBits"]
      );
      const uaJwk = await globalThis.crypto.subtle.exportKey("jwk", pair.privateKey);
      const uaPk = new Uint8Array(await globalThis.crypto.subtle.exportKey("raw", pair.publicKey));
      const auth = randomBytes3(16);
      const fresh = {
        channelId: randomUUID(),
        uaJwk,
        uaPkB64u: b64u(uaPk),
        authB64u: b64u(auth)
      };
      writeJsonAtomic(this.autopushStatePath, fresh, 384);
      return fresh;
    })();
  }
  /**
   * Per-peer Autopush channels (RFC 8292): a channel registered with a sender's VAPID public key accepts pushes only
   * from that sender, so each sending peer gets its own channel keyed by `senderVapidPublicKey`.
   */
  get autopushPeersPath() {
    return join4(this.pushDir, "autopush-peer-channels.json");
  }
  readPeerChannels() {
    if (!existsSync3(this.autopushPeersPath)) return {};
    try {
      const parsed = JSON.parse(readFileSync3(this.autopushPeersPath, "utf8"));
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }
  writePeerChannels(channels) {
    writeJsonAtomic(this.autopushPeersPath, channels, 384);
  }
  async liveChannelFor(ch) {
    return {
      id: ch.channelId,
      ua: { sk: await p256Private(ch.uaJwk), pk: unb64u2(ch.uaPkB64u) },
      auth: unb64u2(ch.authB64u)
    };
  }
  sendAutopushRegister(channelId, vapidPublicKey) {
    const ws = this.autopushWs;
    if (!ws || ws.readyState !== 1) return false;
    try {
      ws.send(JSON.stringify({ messageType: "register", channelID: channelId, key: vapidPublicKey }));
      return true;
    } catch {
      return false;
    }
  }
  /** Returns (creating and registering when needed) the channel bound to `peer`'s sender VAPID key. */
  async ensurePeerChannel(peer, senderVapidPublicKey) {
    const all = this.readPeerChannels();
    let ch = all[peer];
    if (!ch || ch.senderVapidPublicKey !== senderVapidPublicKey) {
      const pair = await globalThis.crypto.subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]);
      ch = {
        channelId: randomUUID(),
        senderVapidPublicKey,
        uaJwk: await globalThis.crypto.subtle.exportKey("jwk", pair.privateKey),
        uaPkB64u: b64u(new Uint8Array(await globalThis.crypto.subtle.exportKey("raw", pair.publicKey))),
        authB64u: b64u(randomBytes3(16))
      };
      all[peer] = ch;
      this.writePeerChannels(all);
    }
    if (ch.endpoint) return ch;
    if (!this.autopushStop) await this.startAutopushListener();
    if (this.autopushLiveChannels) this.autopushLiveChannels[`peer:${peer}`] = await this.liveChannelFor(ch);
    const channelId = ch.channelId;
    const endpoint = await new Promise((resolve5) => {
      const timer = setTimeout(() => {
        this.autopushEndpointWaiters.delete(channelId);
        resolve5(null);
      }, 8e3);
      this.autopushEndpointWaiters.set(channelId, (ep) => {
        clearTimeout(timer);
        resolve5(ep);
      });
      if (!this.sendAutopushRegister(channelId, senderVapidPublicKey)) {
        clearTimeout(timer);
        this.autopushEndpointWaiters.delete(channelId);
        resolve5(null);
      }
    });
    if (!endpoint) {
      throw new Error(`refused ERR_NO_PUSH_CHANNEL: Autopush did not register a channel for ${peer}`);
    }
    return this.readPeerChannels()[peer] ?? { ...ch, endpoint };
  }
  getAutopushStatus() {
    return {
      connected: this.autopushConnected,
      hasChannel: existsSync3(this.autopushStatePath)
    };
  }
  async restoreEnrolledListener() {
    if (this.disposed || !existsSync3(this.autopushStatePath)) return;
    const channels = this.readPeerChannels();
    for (const [peer, channel] of Object.entries(channels)) {
      if (!channel.channelId || !channel.senderVapidPublicKey || !channel.uaJwk) continue;
      if (!await this.host.isAuthorizedPeerKey?.(peer, peer)) continue;
      if (!this.disposed) await this.startAutopushListener();
      return;
    }
  }
  async startAutopushListener(opts) {
    if (this.disposed) return { connected: false, channelReady: false };
    if (this.startPending) return this.startPending;
    const generation = this.generation;
    const start = async () => {
      const owned = await this.pushOwner.acquire(() => {
        void this.restoreEnrolledListener().catch((e) => console.error("Verdant push restore:", String(e)));
      });
      if (!owned || generation !== this.generation) {
        return { connected: false, channelReady: false, otherLocalOwner: !owned };
      }
      return this.connectOwnedAutopush(opts, generation);
    };
    const attempt = start();
    this.startPending = attempt;
    try {
      return await attempt;
    } finally {
      if (this.startPending === attempt) this.startPending = void 0;
    }
  }
  /**
   * Starts the in-process Mozilla Autopush WebSocket listener using Studio's `pushEngine.listen`
   * (45s `{}` keepalive pings, RFC 8291 decryption, idempotent CIDv1 inbox acceptance).
   */
  async connectOwnedAutopush(opts, generation) {
    const wsUrl = opts?.wsUrl ?? "wss://push.services.mozilla.com/";
    if (this.autopushStop && !opts?.rotate) {
      const st = await this.loadOrCreateAutopushState(false);
      return { connected: this.autopushConnected, channelReady: Boolean(st.endpoint), uaid: st.uaid };
    }
    this.stopOwnedConnection();
    await this.replayStoredDirectMessages();
    const stored = await this.loadOrCreateAutopushState(Boolean(opts?.rotate));
    const uaSk = await p256Private(stored.uaJwk);
    const uaPk = unb64u2(stored.uaPkB64u);
    const auth = unb64u2(stored.authB64u);
    const liveState = {
      ...stored.uaid ? { uaid: stored.uaid } : {},
      channels: {
        primary: { id: stored.channelId, ua: { sk: uaSk, pk: uaPk }, auth }
      }
    };
    const peerChannels = this.readPeerChannels();
    if (opts?.rotate && Object.keys(peerChannels).length > 0) {
      for (const ch of Object.values(peerChannels)) delete ch.endpoint;
      this.writePeerChannels(peerChannels);
    }
    for (const [peer, ch] of Object.entries(peerChannels)) {
      liveState.channels[`peer:${peer}`] = await this.liveChannelFor(ch);
    }
    this.autopushLiveChannels = liveState.channels;
    const keys2 = await this.ensureDerivedPushKeys();
    const vapidPubB64u = b64u(keys2.vapidPk);
    if (generation !== this.generation) return { connected: false, channelReady: false };
    return new Promise((resolve5) => {
      let settled = false;
      const done = (res) => {
        if (settled) return;
        settled = true;
        resolve5(res);
      };
      const timer = setTimeout(() => {
        done({ connected: this.autopushConnected, channelReady: Boolean(stored.endpoint), uaid: liveState.uaid });
      }, 6e3);
      let activeWs = null;
      const handle = listen({
        url: wsUrl,
        state: liveState,
        connect: (u) => {
          const ws = new WebSocket(u);
          activeWs = ws;
          this.autopushWs = ws;
          ws.addEventListener("message", (ev) => {
            try {
              const j = JSON.parse(String(ev.data));
              if (j.messageType === "register" && j.status === 200 && j.pushEndpoint && j.channelID !== stored.channelId) {
                const peers = this.readPeerChannels();
                const hit = Object.entries(peers).find(([, ch]) => ch.channelId === j.channelID);
                if (hit) {
                  hit[1].endpoint = j.pushEndpoint;
                  this.writePeerChannels(peers);
                }
                const waiter = j.channelID ? this.autopushEndpointWaiters.get(j.channelID) : void 0;
                if (waiter && j.channelID) {
                  this.autopushEndpointWaiters.delete(j.channelID);
                  waiter(j.pushEndpoint);
                }
                return;
              }
              if (j.messageType === "register" && j.status === 200 && j.pushEndpoint) {
                stored.endpoint = j.pushEndpoint;
                writeJsonAtomic(this.autopushStatePath, stored, 384);
                clearTimeout(timer);
                done({ connected: true, channelReady: true, uaid: stored.uaid });
              }
            } catch {
            }
          });
          return ws;
        },
        onHello: (msg) => {
          this.autopushConnected = true;
          if (stored.uaid && msg.uaid && msg.uaid !== stored.uaid) {
            stored.endpoint = void 0;
            const peers = this.readPeerChannels();
            for (const ch of Object.values(peers)) delete ch.endpoint;
            this.writePeerChannels(peers);
          }
          liveState.channels = this.autopushLiveChannels ?? liveState.channels;
          for (const ch of Object.values(this.readPeerChannels())) {
            if (!ch.endpoint && activeWs && activeWs.readyState === 1) {
              try {
                activeWs.send(JSON.stringify({ messageType: "register", channelID: ch.channelId, key: ch.senderVapidPublicKey }));
              } catch {
              }
            }
          }
          if (msg.uaid) {
            stored.uaid = msg.uaid;
            writeJsonAtomic(this.autopushStatePath, stored, 384);
          }
          if (!stored.endpoint && activeWs && activeWs.readyState === 1) {
            try {
              activeWs.send(
                JSON.stringify({
                  messageType: "register",
                  channelID: stored.channelId,
                  key: vapidPubB64u
                })
              );
            } catch {
            }
          } else {
            clearTimeout(timer);
            done({ connected: true, channelReady: Boolean(stored.endpoint), uaid: stored.uaid });
          }
        },
        onBlock: async ({ block: block2 }) => this.receivePushBlock(block2)
      });
      this.autopushStop = () => {
        clearTimeout(timer);
        this.autopushConnected = false;
        try {
          handle.stop();
        } catch {
        }
      };
    });
  }
  stopAutopushListener() {
    this.generation++;
    this.stopOwnedConnection();
    this.pushOwner.close();
  }
  stopOwnedConnection() {
    if (this.autopushStop) {
      this.autopushStop();
      this.autopushStop = null;
    }
    this.autopushConnected = false;
    this.autopushWs = null;
  }
  /**
   * Produces a fresh HPKE-sealed `verdant/hpke-push-offer/1` for this node's Autopush channel
   * addressed to `peer`'s advertised HPKE public key — NEVER disclosing endpoint/keys in clear.
   */
  async createSealedOfferForPeer(params) {
    const id = await this.host.getIdentity();
    const pkB64u = params.peerHpkePublicKey ?? this.readPeerProfiles()[params.peer]?.hpkePublicKey;
    if (!pkB64u) {
      throw new Error(`refused ERR_UNKNOWN_PEER_KEY: no HPKE public key held for ${params.peer}`);
    }
    const senderVapid = params.senderVapidPublicKey ?? this.readPeerProfiles()[params.peer]?.vapidPublicKey ?? void 0;
    let channel;
    if (senderVapid) {
      channel = await this.ensurePeerChannel(params.peer, senderVapid);
    } else {
      channel = await this.loadOrCreateAutopushState(false);
    }
    if (!channel.endpoint) {
      throw new Error("refused ERR_NO_PUSH_CHANNEL: start verdant_push_listen first to obtain a channel");
    }
    const offerPayload = utf8(
      JSON.stringify({
        endpoint: channel.endpoint,
        keys: { p256dh: channel.uaPkB64u, auth: channel.authB64u },
        signedBy: id.prismId
      })
    );
    const { enc: enc3, ct } = await sealOffer(unb64u2(pkB64u), offerPayload);
    return {
      schema: "verdant/hpke-push-offer/1",
      suite: "DHKEM(X25519,HKDF-SHA256)/HKDF-SHA256/ChaCha20Poly1305",
      forPeer: params.peer,
      enc: b64u(enc3),
      ct: b64u(ct)
    };
  }
  // -------------------------------------------------------------------------
  // In-Process Background `studioGate` Queue Executor
  // -------------------------------------------------------------------------
  launchBackgroundQueueExecutor(job) {
    const runnerScript = join4(this.host.cwd, "scripts", "run-studio-queue-ipns.ts");
    if (process.env.VERDANT_FORGE_AUTO_EXECUTE === "0") return;
    const jobJsonPathEarly = join4(this.forgeJobsDir, `${job.jobId}.json`);
    const refuse = (code, detail) => {
      try {
        const cur = existsSync3(jobJsonPathEarly) ? JSON.parse(readFileSync3(jobJsonPathEarly, "utf8")) : job;
        writeJsonAtomic(jobJsonPathEarly, { ...cur, status: "refused", stage: "preflight", error: code, diagnostics: [`${code}: ${detail}`], updatedAt: (/* @__PURE__ */ new Date()).toISOString() });
      } catch {
      }
      console.error(`forge job ${job.jobId} refused ${code}: ${detail}`);
    };
    if (!existsSync3(runnerScript)) {
      refuse("ERR_FORGE_RUNNER_MISSING", `${runnerScript} not found`);
      return;
    }
    const installedWasm = join4(this.host.cwd, ".verdant", "forge", "verdant-vcs.wasm");
    const custodyWasm = join4(this.authoritiesDir, `${VERDANT_VCS_WASM_SHA256}.bin`);
    let wasmPath = null;
    if (existsSync3(installedWasm)) wasmPath = installedWasm;
    else if (existsSync3(custodyWasm) && sha256HexNode(readFileSync3(custodyWasm)) === VERDANT_VCS_WASM_SHA256) wasmPath = custodyWasm;
    if (!wasmPath) {
      refuse("ERR_VCS_WASM_MISSING", `no verdant-vcs.wasm installed and none in authority custody at sha256 ${VERDANT_VCS_WASM_SHA256}`);
      return;
    }
    void this.host.getIdentity().then(
      (id) => this.runQueueJob(job, runnerScript, wasmPath, `Verdant helper <${id.prismId}>`),
      (err) => refuse("ERR_IDENTITY_UNAVAILABLE", err instanceof Error ? err.message : String(err))
    );
  }
  runQueueJob(job, runnerScript, wasmPath, author) {
    const workDir = join4(this.forgeJobsDir, `${job.jobId}-work`);
    mkdirSync4(workDir, { recursive: true });
    copyFileSync(job.stepsPath, join4(workDir, `${job.jobLabel}.json`));
    const jobJsonPath = join4(this.forgeJobsDir, `${job.jobId}.json`);
    const updateJob = (patch) => {
      try {
        const cur = existsSync3(jobJsonPath) ? JSON.parse(readFileSync3(jobJsonPath, "utf8")) : job;
        writeJsonAtomic(jobJsonPath, { ...cur, ...patch, updatedAt: (/* @__PURE__ */ new Date()).toISOString() });
      } catch {
      }
    };
    updateJob({ status: "running", stage: "vcs-open" });
    const child = spawn3(
      process.execPath,
      [
        "--import",
        "tsx",
        runnerScript,
        `--queue-dir=${workDir}`,
        `--start-kappa=${job.startCapsuleKappa}`,
        `--jobs=${job.jobLabel}`
      ],
      {
        cwd: this.host.cwd,
        stdio: ["ignore", "pipe", "pipe"],
        env: { ...process.env, VERDANT_ROOT: this.host.cwd, VERDANT_AUTHOR: author, VERDANT_VCS_WASM: wasmPath }
      }
    );
    const stderrChunks = [];
    child.stdout?.on("data", (buf) => {
      const line = buf.toString("utf8");
      for (const stage of ["vcs-open", "check", "prove", "build", "contract", "commit", "shard"]) {
        if (line.includes(stage)) updateJob({ stage });
      }
    });
    child.stderr?.on("data", (buf) => {
      stderrChunks.push(buf.toString("utf8").slice(0, 512));
    });
    child.on("close", (code) => {
      const resultsPath = join4(workDir, "queue-1-results.json");
      if (code === 0 && existsSync3(resultsPath)) {
        try {
          const parsed = JSON.parse(readFileSync3(resultsPath, "utf8"));
          const first = parsed.jobs?.[0];
          const passed = Boolean(parsed.ok && first?.ok);
          const compact = this.saveForgeReceipt({
            schema: "verdant/forge-receipt/1",
            jobId: job.jobId,
            jobLabel: job.jobLabel,
            commit: parsed.finalCommit ?? first?.commit,
            capsuleKappa: parsed.finalCapsuleKappa ?? first?.capsuleKappa,
            changedFiles: first?.changedFiles ?? [],
            gate: {
              passed,
              diagnostics: first?.gateResult?.report?.build?.diagnostics ?? []
            }
          });
          updateJob({
            status: passed ? "passed" : "refused",
            stage: "done",
            receipt: compact
          });
          if (job.pushReceiptToPeer) {
            const bytes = new TextEncoder().encode(JSON.stringify(compact));
            void this.handlePushTool("verdant_push_send", {
              peer: job.pushReceiptToPeer,
              blockBase64url: b64u(bytes)
            }).catch(() => {
            });
          }
          return;
        } catch {
        }
      }
      updateJob({
        status: "refused",
        stage: "done",
        gate: { passed: false, diagnostics: [stderrChunks.join("").trim() || `executor exited ${code}`] }
      });
    });
  }
  dispose() {
    this.disposed = true;
    this.stopAutopushListener();
  }
};

// scripts/verdant-mcp-release.ts
init_history_envelope();
function uiReleaseDigestOf(version, commit, mcpSha256) {
  return `verdantui-v${version}@${commit}${mcpSha256 ? `+mcp.sha256-${mcpSha256}` : ""}`;
}
function parseReleaseDigest(digest) {
  const m = /^verdantui-v([0-9A-Za-z.+-]+?)@([0-9a-f]{40})(?:\+mcp\.sha256-([0-9a-f]{64}))?$/.exec(digest);
  return m ? { version: m[1], commit: m[2], mcpSha256: m[3] ?? null } : null;
}
var te13 = new TextEncoder();
async function verifyOwnerGrant(ev, owners, expectedDigest) {
  if (ev?.schema !== "verdant/thread-event/1") return { ok: false, reason: "not a thread event" };
  if (ev.kind !== "approval" && ev.kind !== "decision") return { ok: false, reason: "not an approval" };
  if (ev.data?.decision !== "grant") return { ok: false, reason: "not a grant" };
  if (ev.data?.proposalDigest !== expectedDigest) {
    return { ok: false, reason: `grant names ${String(ev.data?.proposalDigest)}, expected ${expectedDigest}` };
  }
  const owner = owners.find(
    (o) => o.publicKeyXY[0] === ev.publicKeyJwk?.x && o.publicKeyXY[1] === ev.publicKeyJwk?.y
  );
  if (!owner) return { ok: false, reason: `${ev.senderPrismId} did not sign with a release steward key` };
  const unsigned = {
    schema: ev.schema,
    threadId: ev.threadId,
    kind: ev.kind,
    at: ev.at,
    senderPrismId: ev.senderPrismId,
    senderKind: ev.senderKind,
    mlsEpoch: ev.mlsEpoch,
    body: ev.body,
    ...ev.data !== void 0 ? { data: ev.data } : {}
  };
  const digest = `blake3:${blake3(te13.encode(jcs(unsigned)))}`;
  if (ev.digest !== digest) return { ok: false, reason: "digest mismatch" };
  if (ev.id !== `evt-${digest.slice(7, 19)}`) return { ok: false, reason: "id mismatch" };
  const hex3 = ev.signatureHex ?? "";
  if (!/^[0-9a-f]{128}$/i.test(hex3)) return { ok: false, reason: "malformed signature" };
  const sig = new Uint8Array(hex3.match(/../g).map((h) => parseInt(h, 16)));
  const key = await globalThis.crypto.subtle.importKey(
    "jwk",
    { kty: "EC", crv: "P-256", x: owner.publicKeyXY[0], y: owner.publicKeyXY[1], ext: true },
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["verify"]
  );
  const valid = await globalThis.crypto.subtle.verify(
    { name: "ECDSA", hash: "SHA-256" },
    key,
    sig,
    te13.encode(jcs({ ...unsigned, digest: ev.digest }))
  );
  return valid ? { ok: true } : { ok: false, reason: "invalid signature" };
}

// scripts/release-qa-binding.ts
init_studioGeneratorCatalog();
init_verdantReleaseDeployer();

// scripts/release-ledger.ts
var RELEASE_RECEIPTS_SCHEMA = "verdant-ui/release-receipts/1";
function finalTargetStates(receipts) {
  const last = /* @__PURE__ */ new Map();
  for (const r of receipts) {
    const prev = last.get(r.target);
    if (!prev || r.ordinal >= prev.ordinal) {
      last.set(r.target, { target: r.target, state: r.state, ordinal: r.ordinal, ...r.reason ? { reason: r.reason } : {} });
    }
  }
  return [...last.values()].map(({ ordinal: _o, ...t }) => t);
}

// src/engine/verdantObserverOps.ts
var IngressBudget = class {
  constructor(bytesPerSecond = 64 * 1024, burstBytes = 512 * 1024, quarantineMs = 10 * 6e4) {
    this.bytesPerSecond = bytesPerSecond;
    this.burstBytes = burstBytes;
    this.quarantineMs = quarantineMs;
    this.buckets = /* @__PURE__ */ new Map();
  }
  admit(sender, bytes, now) {
    const b = this.buckets.get(sender) ?? { tokens: this.burstBytes, at: now, quarantinedUntil: 0 };
    this.buckets.set(sender, b);
    if (now < b.quarantinedUntil) return { ok: false, reason: "quarantined" };
    b.tokens = Math.min(this.burstBytes, b.tokens + (now - b.at) / 1e3 * this.bytesPerSecond);
    b.at = now;
    if (bytes > b.tokens) {
      b.quarantinedUntil = now + this.quarantineMs;
      return { ok: false, reason: "over-budget" };
    }
    b.tokens -= bytes;
    return { ok: true };
  }
  quarantined(now) {
    return [...this.buckets].filter(([, b]) => now < b.quarantinedUntil).map(([s]) => s);
  }
};

// src/engine/verdantSpaceProposals.ts
var SPACE_PROPOSAL_SCHEMA = "verdant-ui/space-proposal/1";
var SPACE_REVISION_SCHEMA = "verdant-ui/space-proposal-revision/1";
var SPACE_AGREEMENT_SCHEMA = "verdant-ui/space-proposal-agreement/1";
var SPACE_PROMOTION_SCHEMA = "verdant-ui/space-proposal-promotion/1";
var SPACE_GATE_RECEIPT_SCHEMA = "verdant-ui/space-gate-receipt/1";
var SPACE_QUALIFICATION_STATUS_SCHEMA = "verdant-ui/space-qualification-status/1";
var SPACE_STEWARD_SIGNATURE_SCHEMA = "verdant-ui/space-proposal-signature/1";
var SPACE_WITHDRAWAL_SCHEMA = "verdant-ui/space-proposal-withdrawal/1";
var REQUIRED_RELEASE_GATES = [
  "prism:build",
  "prism:check",
  "prism:vectors",
  "eval:surface",
  "eval:facets",
  "ratchet",
  "studio:check",
  "lint",
  "test",
  "send-receive-liveness",
  "test:bench",
  "build:pages"
];
var data = (e) => e.data && typeof e.data === "object" ? e.data : {};
var str = (v) => typeof v === "string" ? v : "";
function extractRequiredGates(d) {
  const fromData = Array.isArray(d.requiredGates) ? d.requiredGates.map(str).filter(Boolean) : null;
  if (fromData) return [...new Set(fromData)];
  const bodyObj = d.body && typeof d.body === "object" ? d.body : null;
  if (bodyObj && Array.isArray(bodyObj.requiredGates)) {
    return [...new Set(bodyObj.requiredGates.map(str).filter(Boolean))];
  }
  return null;
}
var VALID_MISSING_BINDINGS = /* @__PURE__ */ new Set(["executableRegistration", "executorGrant", "assessorAppointment"]);
function parseChromiumCases(v) {
  if (!Array.isArray(v)) return void 0;
  const list = [...new Set(v.map(str).filter(Boolean))];
  return list.length > 0 ? list : void 0;
}
function parseGateEntries(d) {
  const out = [];
  const topChromium = parseChromiumCases(d.chromiumCases);
  if (Array.isArray(d.gates)) {
    for (const item of d.gates) {
      if (!item || typeof item !== "object") continue;
      const rec = item;
      const gate2 = str(rec.gate) || str(rec.name);
      if (!gate2) continue;
      const ok2 = rec.ok === true || rec.passed === true || rec.state === "passed";
      const ms2 = typeof rec.ms === "number" && Number.isFinite(rec.ms) ? rec.ms : void 0;
      const reason2 = str(rec.reason) || void 0;
      const chromiumCases = parseChromiumCases(rec.chromiumCases) ?? (gate2 === "test" ? topChromium : void 0);
      out.push({ gate: gate2, ok: ok2, ...ms2 !== void 0 ? { ms: ms2 } : {}, ...reason2 ? { reason: reason2 } : {}, ...chromiumCases ? { chromiumCases } : {} });
    }
    return out;
  }
  const gate = str(d.gate) || str(d.name);
  if (!gate) return out;
  const ok = d.ok === true || d.passed === true || d.state === "passed";
  const ms = typeof d.ms === "number" && Number.isFinite(d.ms) ? d.ms : void 0;
  const reason = str(d.reason) || void 0;
  out.push({ gate, ok, ...ms !== void 0 ? { ms } : {}, ...reason ? { reason } : {}, ...topChromium ? { chromiumCases: topChromium } : {} });
  return out;
}
function foldSpaceProposals(events, opts) {
  const ordered = [...events].sort((a, b) => a.at === b.at ? a.id < b.id ? -1 : 1 : a.at < b.at ? -1 : 1);
  const byId = /* @__PURE__ */ new Map();
  for (const e of ordered) {
    const d = data(e);
    const schema = str(d.schema);
    if (schema === SPACE_PROPOSAL_SCHEMA) {
      const id = str(d.proposalId);
      const refiners = Array.isArray(d.refiners) ? [...new Set(d.refiners.map(str).filter(Boolean))] : [];
      if (!id || byId.has(id) || refiners.length === 0 || !refiners.includes(e.senderPrismId) || !str(d.digest)) continue;
      const context = str(d.context);
      const declaredGates = extractRequiredGates(d) ?? [];
      const requiredGates = opts.requiredGates ? [...new Set(opts.requiredGates(context, { id, declaredGates, body: d.body }).filter(Boolean))] : declaredGates;
      byId.set(id, {
        id,
        context,
        proposer: e.senderPrismId,
        refiners,
        agreements: /* @__PURE__ */ new Map(),
        status: "refining",
        signatures: /* @__PURE__ */ new Map(),
        requiredGates,
        gateReceiptsByRev: /* @__PURE__ */ new Map(),
        qualificationRunByRev: /* @__PURE__ */ new Map(),
        refusals: [],
        revisions: [{ number: 1, digest: str(d.digest), author: e.senderPrismId, eventId: e.id, at: e.at, title: str(d.title), summary: str(d.summary), body: d.body }]
      });
      continue;
    }
    const p = byId.get(str(d.proposalId));
    if (!p) continue;
    const latest = p.revisions[p.revisions.length - 1];
    const refuse = (why) => p.refusals.push(`${e.id}: ${why}`);
    if (schema === SPACE_REVISION_SCHEMA) {
      if (p.status !== "refining") {
        refuse("revision after promotion");
        continue;
      }
      if (!p.refiners.includes(e.senderPrismId)) {
        refuse("revision by a non-refiner");
        continue;
      }
      if (Number(d.revision) !== latest.number + 1 || str(d.parent) !== latest.digest || !str(d.digest)) {
        refuse("revision does not extend the latest revision");
        continue;
      }
      const revBody = d.body;
      p.revisions.push({ number: latest.number + 1, digest: str(d.digest), author: e.senderPrismId, eventId: e.id, at: e.at, title: str(d.title) || latest.title, summary: str(d.summary) || latest.summary, body: revBody });
      p.agreements.clear();
      const updatedGates = extractRequiredGates(d);
      if (updatedGates) {
        p.requiredGates = opts.requiredGates ? [...new Set(opts.requiredGates(p.context, { id: p.id, declaredGates: updatedGates, body: revBody }).filter(Boolean))] : updatedGates;
      }
    } else if (schema === SPACE_AGREEMENT_SCHEMA) {
      if (p.status !== "refining") continue;
      if (!p.refiners.includes(e.senderPrismId)) {
        refuse("agreement by a non-refiner");
        continue;
      }
      if (str(d.revisionDigest) !== latest.digest) {
        refuse("agreement names a superseded revision");
        continue;
      }
      p.agreements.set(e.senderPrismId, latest.digest);
    } else if (schema === SPACE_QUALIFICATION_STATUS_SCHEMA) {
      if (p.status === "withdrawn") {
        refuse("qualification status after withdrawal");
        continue;
      }
      if (str(d.revisionDigest) !== latest.digest) {
        refuse("qualification status names a superseded revision");
        continue;
      }
      const runId = str(d.runId);
      const st = str(d.state);
      if (!runId || !["pending", "running", "passed", "refused"].includes(st)) {
        refuse("malformed qualification status");
        continue;
      }
      const missingBindings = Array.isArray(d.missingBindings) ? [...new Set(d.missingBindings.map(str).filter((b) => VALID_MISSING_BINDINGS.has(b)))] : [];
      const dispatchCount = typeof d.dispatchCount === "number" && Number.isFinite(d.dispatchCount) ? d.dispatchCount : void 0;
      p.qualificationRunByRev.set(latest.digest, {
        runId,
        revisionDigest: latest.digest,
        state: st,
        eventId: e.id,
        signer: e.senderPrismId,
        at: e.at,
        ...str(d.candidateCommit) ? { candidateCommit: str(d.candidateCommit) } : {},
        ...str(d.candidateTree) ? { candidateTree: str(d.candidateTree) } : {},
        missingBindings,
        ...str(d.executableRegistrationId) ? { executableRegistrationId: str(d.executableRegistrationId) } : {},
        ...str(d.executorGrantId) ? { executorGrantId: str(d.executorGrantId) } : {},
        ...str(d.assessorBindingId) ? { assessorBindingId: str(d.assessorBindingId) } : {},
        ...str(d.assessorBindingSha256) ? { assessorBindingSha256: str(d.assessorBindingSha256) } : {},
        ...dispatchCount !== void 0 ? { dispatchCount } : {},
        ...str(d.reason) ? { reason: str(d.reason) } : {}
      });
    } else if (schema === SPACE_GATE_RECEIPT_SCHEMA) {
      if (p.status === "withdrawn") {
        refuse("gate receipt after withdrawal");
        continue;
      }
      if (str(d.revisionDigest) !== latest.digest) {
        refuse("gate receipt names a superseded revision");
        continue;
      }
      const entries = parseGateEntries(d);
      if (entries.length === 0) {
        refuse("gate receipt names no gate");
        continue;
      }
      const runId = str(d.runId) || void 0;
      const candidateCommit = str(d.candidateCommit) || void 0;
      const candidateTree = str(d.candidateTree) || void 0;
      const assessorBindingId = str(d.assessorBindingId) || void 0;
      const assessorBindingSha256 = str(d.assessorBindingSha256) || void 0;
      const executableRegistrationId = str(d.executableRegistrationId) || void 0;
      const executorGrantId = str(d.executorGrantId) || void 0;
      if (opts.verifyGateReceipt) {
        const verified = opts.verifyGateReceipt({
          proposalId: p.id,
          context: p.context,
          revisionDigest: latest.digest,
          signer: e.senderPrismId,
          eventId: e.id,
          at: e.at,
          ...runId ? { runId } : {},
          ...candidateCommit ? { candidateCommit } : {},
          ...candidateTree ? { candidateTree } : {},
          ...assessorBindingId ? { assessorBindingId } : {},
          ...assessorBindingSha256 ? { assessorBindingSha256 } : {},
          ...executableRegistrationId ? { executableRegistrationId } : {},
          ...executorGrantId ? { executorGrantId } : {}
        });
        if (!verified.ok) {
          refuse(`${verified.code}: ${verified.reason}`);
          continue;
        }
      }
      let map = p.gateReceiptsByRev.get(latest.digest);
      if (!map) {
        map = /* @__PURE__ */ new Map();
        p.gateReceiptsByRev.set(latest.digest, map);
      }
      for (const entry of entries) {
        map.set(entry.gate, {
          gate: entry.gate,
          revisionDigest: latest.digest,
          ok: entry.ok,
          eventId: e.id,
          signer: e.senderPrismId,
          at: e.at,
          ...entry.ms !== void 0 ? { ms: entry.ms } : {},
          ...entry.reason ? { reason: entry.reason } : {},
          ...runId ? { runId } : {},
          ...candidateCommit ? { candidateCommit } : {},
          ...candidateTree ? { candidateTree } : {},
          ...assessorBindingId ? { assessorBindingId } : {},
          ...assessorBindingSha256 ? { assessorBindingSha256 } : {},
          ...executableRegistrationId ? { executableRegistrationId } : {},
          ...executorGrantId ? { executorGrantId } : {},
          ...entry.chromiumCases ? { chromiumCases: entry.chromiumCases } : {}
        });
      }
    } else if (schema === SPACE_PROMOTION_SCHEMA) {
      if (p.status !== "refining") continue;
      if (!p.refiners.includes(e.senderPrismId)) {
        refuse("promotion by a non-refiner");
        continue;
      }
      if (str(d.revisionDigest) !== latest.digest) {
        refuse("promotion names a superseded revision");
        continue;
      }
      if (!p.refiners.every((r) => p.agreements.get(r) === latest.digest)) {
        refuse("promotion before every refiner agreed");
        continue;
      }
      p.status = "promoted";
      p.promotedAt = e.at;
    } else if (schema === SPACE_STEWARD_SIGNATURE_SCHEMA) {
      if (p.status !== "promoted" && p.status !== "signed") {
        refuse("steward signature before promotion");
        continue;
      }
      if (str(d.revisionDigest) !== latest.digest) {
        refuse("signature names another revision");
        continue;
      }
      const signedAtMs = Date.parse(e.at);
      if (!opts.stewardsOf(p.context, signedAtMs).includes(e.senderPrismId) || opts.maySign && !opts.maySign(e.senderPrismId, p.context, signedAtMs)) {
        refuse(`signer is not a steward of ${p.context}`);
        continue;
      }
      const requiresGates = typeof opts.requireNonEmptyGates === "function" ? opts.requireNonEmptyGates(p.context) : opts.requireNonEmptyGates;
      if (requiresGates && p.requiredGates.length === 0) {
        refuse(`ERR_NO_REQUIRED_GATES: cannot admit steward signature with 0/0 required gates for ${latest.digest}`);
        continue;
      }
      if (p.requiredGates.length > 0) {
        const receipts = p.gateReceiptsByRev.get(latest.digest);
        const unpassed = p.requiredGates.filter((g2) => receipts?.get(g2)?.ok !== true);
        if (unpassed.length > 0) {
          refuse(`ERR_UNSIGNED_RELEASE: gate receipts incomplete or failed for ${latest.digest} (${unpassed.join(", ")})`);
          continue;
        }
      }
      if (!p.signatures.has(e.senderPrismId)) {
        p.signatures.set(e.senderPrismId, {
          signer: e.senderPrismId,
          eventId: e.id,
          at: e.at,
          revisionDigest: latest.digest
        });
      }
      const t = opts.threshold(p.context);
      if (t !== void 0 && t >= 1 && p.signatures.size >= t) p.status = "signed";
    } else if (schema === SPACE_WITHDRAWAL_SCHEMA) {
      if (e.senderPrismId !== p.proposer || p.status === "signed") {
        refuse("withdrawal not allowed");
        continue;
      }
      p.status = "withdrawn";
    }
  }
  return [...byId.values()].map((p) => {
    const latest = p.revisions[p.revisions.length - 1];
    const latestReceipts = p.gateReceiptsByRev.get(latest.digest);
    const gateReceipts = latestReceipts ? [...latestReceipts.values()] : [];
    const signatureList = [...p.signatures.values()];
    return {
      id: p.id,
      context: p.context,
      proposer: p.proposer,
      refiners: p.refiners,
      revisions: p.revisions,
      agreedOnLatest: p.refiners.filter((r) => p.agreements.get(r) === latest.digest || p.status !== "refining" && p.status !== "withdrawn"),
      status: p.status,
      ...p.promotedAt ? { promotedAt: p.promotedAt } : {},
      ...signatureList.length ? { signedBy: signatureList.map((s) => s.signer), signatures: signatureList } : {},
      requiredGates: p.requiredGates,
      gateReceipts,
      ...p.qualificationRunByRev.get(latest.digest) ? { qualificationRun: p.qualificationRunByRev.get(latest.digest) } : {},
      refusals: p.refusals
    };
  });
}
var SPACE_COMMENT_SCHEMA = "verdant-ui/space-proposal-comment/1";
var STEP_TEXT = {
  [SPACE_PROPOSAL_SCHEMA]: () => "proposed revision 1",
  [SPACE_REVISION_SCHEMA]: (d) => `revised to revision ${Number(d.revision)}${str(d.summary) ? `: ${str(d.summary)}` : ""}`,
  [SPACE_AGREEMENT_SCHEMA]: () => "agreed",
  [SPACE_GATE_RECEIPT_SCHEMA]: (d) => {
    const entries = parseGateEntries(d);
    if (entries.length === 0) return "recorded gate receipt";
    if (entries.length === 1) return `recorded gate ${entries[0].gate}: ${entries[0].ok ? "passed" : "failed"}`;
    const passed = entries.filter((g2) => g2.ok).length;
    return `recorded ${passed}/${entries.length} gate receipts`;
  },
  [SPACE_PROMOTION_SCHEMA]: () => "promoted it for steward signature",
  [SPACE_STEWARD_SIGNATURE_SCHEMA]: () => "signed as steward",
  [SPACE_WITHDRAWAL_SCHEMA]: () => "withdrew it"
};

// scripts/verdant-mcp-server.ts
init_verdantStewardship();
function isSafeThreadId(threadId) {
  if (typeof threadId !== "string") return false;
  const clean = threadId.trim();
  if (!clean || clean !== threadId) return false;
  if (clean.includes("..") || clean.startsWith(".")) return false;
  return /^[a-zA-Z0-9._-]+$/.test(clean);
}
function assertSafeThreadId(threadId) {
  if (!isSafeThreadId(threadId)) {
    throw new Error(`refused ERR_INVALID_THREAD_ID: unsafe threadId "${String(threadId)}"`);
  }
  return threadId;
}
var STUDIO_STEWARD_CONTEXT = "verdant-studio";
var HELD_SENDS_FILE = "held-sends.jsonl";
var DURABLE_OUTBOX_FILE = "durable-outbox.json";
var IDENTITY_STREAM_SPEC = "verdant/identity-stream/1";
var MCP_IN_PROCESS_LOCKS = /* @__PURE__ */ new Map();
var MCP_ACTIVE_TURNS = /* @__PURE__ */ new Map();
function safeMailboxFileKey(mailboxId) {
  return mailboxId.replace(/[^a-zA-Z0-9._-]/g, "_");
}
var NativeFileMailboxReservationStore = class {
  constructor(dataDir) {
    this.dataDir = dataDir;
    this.rootKey = resolve4(dataDir);
    this.locksDir = join6(dataDir, "mailbox-locks");
    this.reservationsDir = join6(dataDir, "mailbox-reservations");
    this.checkpointsDir = join6(dataDir, "mailbox-checkpoints");
    this.fencesDir = join6(dataDir, "mailbox-fences");
    this.headFilePath = join6(dataDir, "ipns-mailbox-head.json");
  }
  turnKey(mailboxId) {
    return `${this.rootKey}:${mailboxId}`;
  }
  fencePath(mailboxId) {
    return join6(this.fencesDir, `${safeMailboxFileKey(mailboxId)}.json`);
  }
  reservationPath(mailboxId) {
    return join6(this.reservationsDir, `${safeMailboxFileKey(mailboxId)}.json`);
  }
  checkpointPath(mailboxId) {
    return join6(this.checkpointsDir, `${safeMailboxFileKey(mailboxId)}.json`);
  }
  lockPath(mailboxId) {
    return join6(this.locksDir, `${safeMailboxFileKey(mailboxId)}.lock`);
  }
  readHighestFence(mailboxId) {
    const p = this.fencePath(mailboxId);
    if (!existsSync4(p)) return 0;
    try {
      const parsed = JSON.parse(readFileSync4(p, "utf8"));
      return typeof parsed.highestFenceToken === "number" && Number.isFinite(parsed.highestFenceToken) ? parsed.highestFenceToken : 0;
    } catch {
      return 0;
    }
  }
  writeHighestFence(mailboxId, fenceToken) {
    mkdirSync6(this.fencesDir, { recursive: true });
    writeJsonAtomic(this.fencePath(mailboxId), {
      mailboxId,
      highestFenceToken: fenceToken
    });
  }
  nextFenceToken(mailboxId) {
    const next = this.readHighestFence(mailboxId) + 1;
    this.writeHighestFence(mailboxId, next);
    return next;
  }
  async runLocked(mailboxId, fn) {
    const key = this.turnKey(mailboxId);
    const prev = MCP_IN_PROCESS_LOCKS.get(key) ?? Promise.resolve();
    const runWithFsLock = async () => {
      mkdirSync6(this.locksDir, { recursive: true });
      const lp = this.lockPath(mailboxId);
      const deadline = Date.now() + 1e4;
      let acquiredFd = null;
      while (acquiredFd === null) {
        try {
          acquiredFd = openSync(lp, "wx", 384);
          writeFileSync4(acquiredFd, JSON.stringify({ pid: process.pid, at: Date.now() }));
        } catch (err) {
          const code = err.code;
          if (code !== "EEXIST") throw err;
          try {
            const st = statSync2(lp);
            if (Date.now() - st.mtimeMs > 3e4) {
              rmSync2(lp, { force: true });
              continue;
            }
          } catch {
            continue;
          }
          if (Date.now() > deadline) {
            throw new Error(`refused ERR_MAILBOX_LOCK_TIMEOUT: timed out acquiring lock for ${mailboxId}`);
          }
          await new Promise((r) => setTimeout(r, 8));
        }
      }
      try {
        return await fn();
      } finally {
        try {
          closeSync(acquiredFd);
        } catch {
        }
        try {
          unlinkSync2(lp);
        } catch {
        }
      }
    };
    const nextRun = prev.then(runWithFsLock, runWithFsLock);
    const tail = nextRun.then(
      () => void 0,
      () => void 0
    );
    MCP_IN_PROCESS_LOCKS.set(key, tail);
    try {
      return await nextRun;
    } finally {
      if (MCP_IN_PROCESS_LOCKS.get(key) === tail) {
        MCP_IN_PROCESS_LOCKS.delete(key);
      }
    }
  }
  async loadReservation(mailboxId) {
    const p = this.reservationPath(mailboxId);
    if (!existsSync4(p)) return null;
    try {
      const parsed = JSON.parse(readFileSync4(p, "utf8"));
      return parsed?.schema === "verdant/mailbox-head-reservation/1" ? parsed : null;
    } catch {
      return null;
    }
  }
  async saveReservation(reservation, opts) {
    const existing = await this.loadReservation(reservation.mailboxId);
    if (opts?.expectedFenceToken !== void 0 && existing && existing.fenceToken !== opts.expectedFenceToken) {
      throw new Error(
        `refused ERR_STALE_FENCE_TOKEN: expected fence ${opts.expectedFenceToken}, active fence ${existing.fenceToken}`
      );
    }
    const maxKnownFence = this.readHighestFence(reservation.mailboxId);
    if (opts?.expectedFenceToken !== void 0 && opts.expectedFenceToken < maxKnownFence) {
      throw new Error(
        `refused ERR_STALE_FENCE_TOKEN: fence ${opts.expectedFenceToken} superseded by ${maxKnownFence}`
      );
    }
    if (reservation.fenceToken > maxKnownFence) {
      this.writeHighestFence(reservation.mailboxId, reservation.fenceToken);
    }
    mkdirSync6(this.reservationsDir, { recursive: true });
    const next = { ...reservation, updatedAt: (/* @__PURE__ */ new Date()).toISOString() };
    writeJsonAtomic(this.reservationPath(reservation.mailboxId), next);
    return next;
  }
  async acquireReservation(params) {
    return this.runLocked(params.mailboxId, async () => {
      const existing = await this.loadReservation(params.mailboxId);
      if (existing) {
        if (existing.eventId !== params.eventId) {
          return { status: "other-reserved", reservation: existing };
        }
        return { status: "resumed", reservation: existing };
      }
      const cp = await this.loadCheckpoint(params.mailboxId);
      const fenceToken = this.nextFenceToken(params.mailboxId);
      const created = {
        schema: "verdant/mailbox-head-reservation/1",
        mailboxId: params.mailboxId,
        reservationId: `rsv-${fenceToken}-${params.eventId.slice(0, 16)}`,
        fenceToken,
        writerId: params.writerId,
        eventId: params.eventId,
        ...params.threadId ? { threadId: params.threadId } : {},
        ...params.originalAudience ? { originalAudience: [...params.originalAudience] } : {},
        ...params.destinationKeyId ? { destinationKeyId: params.destinationKeyId } : {},
        verifiedParentSeq: cp?.sequence ?? 0,
        ...cp?.envelopeId ? { verifiedParentEnvelopeId: cp.envelopeId } : {},
        ...cp?.digest ? { verifiedParentEnvelopeDigest: cp.digest } : {},
        ...cp?.envelopeJson ? { verifiedParentEnvelopeJson: cp.envelopeJson } : {},
        nextSequence: (cp?.sequence ?? 0) + 1,
        state: "reserved",
        outcomeUnknown: false,
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
      await this.saveReservation(created);
      return { status: "acquired", reservation: created };
    });
  }
  async fenceReservation(params) {
    return this.runLocked(params.mailboxId, async () => {
      const existing = await this.loadReservation(params.mailboxId);
      if (!existing) {
        throw new Error(`refused ERR_RESERVATION_MISSING: no active reservation for ${params.mailboxId}`);
      }
      if (existing.eventId !== params.eventId) {
        throw new Error(`refused ERR_OTHER_EVENT_RESERVED: mailbox reserved by ${existing.eventId}`);
      }
      if (existing.fenceToken !== params.expectedFenceToken) {
        throw new Error(
          `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.expectedFenceToken}, active fence ${existing.fenceToken}`
        );
      }
      const nextFence = this.nextFenceToken(params.mailboxId);
      const fenced = {
        ...existing,
        fenceToken: nextFence,
        writerId: params.writerId,
        candidateRecordBase64: void 0,
        signedDependencies: void 0,
        prev: void 0,
        envelopeId: void 0,
        envelopeDigest: void 0,
        envelopeJson: void 0,
        outcomeUnknown: false,
        state: "reserved",
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
      return this.saveReservation(fenced);
    });
  }
  async commitCheckpointAndRelease(params) {
    return this.runLocked(params.mailboxId, async () => {
      const existing = await this.loadReservation(params.mailboxId);
      if (!existing || existing.reservationId !== params.reservationId) {
        throw new Error(`refused ERR_RESERVATION_MISMATCH: cannot commit released or foreign reservation`);
      }
      if (existing.fenceToken !== params.fenceToken) {
        throw new Error(
          `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.fenceToken}, active fence ${existing.fenceToken}`
        );
      }
      const prevCp = await this.loadCheckpoint(params.mailboxId);
      const nextCp = {
        schema: "verdant/mailbox-checkpoint/1",
        mailboxId: params.mailboxId,
        sequence: Math.max(prevCp?.sequence ?? 0, params.sequence),
        fenceToken: params.fenceToken,
        envelopeId: params.envelopeId,
        digest: params.digest,
        envelopeJson: params.envelopeJson,
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
      await this.saveCheckpoint(nextCp);
      rmSync2(this.reservationPath(params.mailboxId), { force: true });
      return nextCp;
    });
  }
  async loadCheckpoint(mailboxId) {
    const p = this.checkpointPath(mailboxId);
    let cp = null;
    if (existsSync4(p)) {
      try {
        const parsed = JSON.parse(readFileSync4(p, "utf8"));
        if (parsed?.schema === "verdant/mailbox-checkpoint/1") cp = parsed;
      } catch {
        cp = null;
      }
    }
    if (existsSync4(this.headFilePath)) {
      try {
        const h = JSON.parse(readFileSync4(this.headFilePath, "utf8"));
        if (h.ipnsName === mailboxId && typeof h.sequence === "number" && h.sequence > (cp?.sequence ?? 0) && h.envelopeId && h.digest && h.envelopeJson) {
          cp = {
            schema: "verdant/mailbox-checkpoint/1",
            mailboxId,
            sequence: h.sequence,
            fenceToken: cp?.fenceToken ?? 0,
            envelopeId: h.envelopeId,
            digest: h.digest,
            envelopeJson: h.envelopeJson,
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
        }
      } catch {
      }
    }
    return cp;
  }
  async saveCheckpoint(checkpoint) {
    mkdirSync6(this.checkpointsDir, { recursive: true });
    const prev = await this.loadCheckpoint(checkpoint.mailboxId);
    if (prev && prev.sequence > checkpoint.sequence) return;
    writeJsonAtomic(this.checkpointPath(checkpoint.mailboxId), checkpoint);
    mkdirSync6(this.dataDir, { recursive: true });
    writeJsonAtomic(this.headFilePath, {
      ipnsName: checkpoint.mailboxId,
      sequence: checkpoint.sequence,
      envelopeId: checkpoint.envelopeId,
      digest: checkpoint.digest,
      envelopeJson: checkpoint.envelopeJson
    });
  }
  async waitForActiveTurn(mailboxId) {
    const active = MCP_ACTIVE_TURNS.get(this.turnKey(mailboxId));
    if (!active) return false;
    await active.promise;
    return true;
  }
  beginActiveTurn(mailboxId) {
    const key = this.turnKey(mailboxId);
    let resolveFn = () => {
    };
    const promise = new Promise((res) => {
      resolveFn = res;
    });
    const entry = { promise, resolve: resolveFn };
    MCP_ACTIVE_TURNS.set(key, entry);
    return () => {
      if (MCP_ACTIVE_TURNS.get(key) === entry) {
        MCP_ACTIVE_TURNS.delete(key);
      }
      resolveFn();
    };
  }
};
var MCP_DIRECT_CLAIM_LOCKS = /* @__PURE__ */ new Map();
var NativeFileDirectRecipientClaimStore = class extends MemoryDirectRecipientClaimStore {
  constructor(dataDir) {
    super();
    this.rootKey = resolve4(dataDir);
    this.claimsDir = join6(dataDir, "direct-claims");
  }
  fileStem(eventId, recipientPrismId) {
    return createHash4("sha256").update(`${eventId}::${recipientPrismId}`).digest("hex").slice(0, 32);
  }
  async runClaimLocked(eventId, recipientPrismId, fn) {
    const stem = this.fileStem(eventId, recipientPrismId);
    const lockKey = `${this.rootKey}:${stem}`;
    const prev = MCP_DIRECT_CLAIM_LOCKS.get(lockKey) ?? Promise.resolve();
    const runWithLock = async () => {
      mkdirSync6(this.claimsDir, { recursive: true });
      const lp = join6(this.claimsDir, `${stem}.lock`);
      const deadline = Date.now() + 1e4;
      let acquiredFd = null;
      while (acquiredFd === null) {
        try {
          acquiredFd = openSync(lp, "wx", 384);
          writeFileSync4(acquiredFd, JSON.stringify({ pid: process.pid, at: Date.now() }));
        } catch (err) {
          const code = err.code;
          if (code !== "EEXIST") throw err;
          try {
            const st = statSync2(lp);
            if (Date.now() - st.mtimeMs > 3e4) {
              rmSync2(lp, { force: true });
              continue;
            }
          } catch {
            continue;
          }
          if (Date.now() > deadline) {
            throw new Error(`refused ERR_DIRECT_LOCK_TIMEOUT: timed out acquiring direct lock`);
          }
          await new Promise((r) => setTimeout(r, 8));
        }
      }
      try {
        return await fn();
      } finally {
        try {
          closeSync(acquiredFd);
        } catch {
        }
        try {
          unlinkSync2(lp);
        } catch {
        }
      }
    };
    const nextRun = prev.then(runWithLock, runWithLock);
    const tail = nextRun.then(
      () => void 0,
      () => void 0
    );
    MCP_DIRECT_CLAIM_LOCKS.set(lockKey, tail);
    try {
      return await nextRun;
    } finally {
      if (MCP_DIRECT_CLAIM_LOCKS.get(lockKey) === tail) {
        MCP_DIRECT_CLAIM_LOCKS.delete(lockKey);
      }
    }
  }
  async loadClaim(eventId, recipientPrismId) {
    return this.readClaim(eventId, recipientPrismId);
  }
  readClaim(eventId, recipientPrismId) {
    const p = join6(this.claimsDir, `${this.fileStem(eventId, recipientPrismId)}.json`);
    if (!existsSync4(p)) return null;
    try {
      const parsed = JSON.parse(readFileSync4(p, "utf8"));
      return parsed?.schema === "verdant/direct-claim/1" ? parsed : null;
    } catch {
      return null;
    }
  }
  async saveClaim(state) {
    mkdirSync6(this.claimsDir, { recursive: true });
    writeJsonAtomic(join6(this.claimsDir, `${this.fileStem(state.eventId, state.recipientPrismId)}.json`), state);
  }
};
var IDENTITY_STREAM_FILENAME = "verdant-identity-stream.json";
var IDENTITY_STREAM_GIST_DESC = "Verdant GitHub Identity Stream \u2014 Prism ID Sync & Stitch Rendezvous";
var STITCH_RELAY_URL = "https://ntfy.sh";
function verifyCandidateManifestAndMediaInventory(params) {
  const body = params.body;
  if (!body) return { ok: true };
  const candidateManifest = body.candidateManifest && typeof body.candidateManifest === "object" ? body.candidateManifest : void 0;
  const candidateRoutesRaw = Array.isArray(body.transportRoutes) ? body.transportRoutes : candidateManifest && Array.isArray(candidateManifest.transportRoutes) ? candidateManifest.transportRoutes : null;
  if (candidateRoutesRaw) {
    const minWriters = typeof body.minIndependentWriters === "number" && Number.isFinite(body.minIndependentWriters) ? body.minIndependentWriters : 2;
    const qualification = qualifyReleaseIpnsWriters(candidateRoutesRaw, {
      minIndependentWriters: minWriters
    });
    if (!qualification.ok) {
      return {
        ok: false,
        code: "ERR_SINGLE_HOST_DEPENDENCY",
        reason: qualification.reason ?? "refused ERR_SINGLE_HOST_DEPENDENCY"
      };
    }
  }
  return { ok: true };
}
var MCP_LOG_SEVERITY = {
  debug: 0,
  info: 1,
  notice: 2,
  warning: 3,
  error: 4,
  critical: 5,
  alert: 6,
  emergency: 7
};
var DEFAULT_DELEGATED_ROUTING_URL = DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL;
var VERDANT_UI_ORIGIN = "https://afflom.github.io";
var DEFAULT_FOLLOWED_IPNS_MAILBOXES = [];
var te14 = new TextEncoder();
function toHex3(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
async function signBytesEcdsa(identity, payload) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2 || !identity.privateKeyJwk) {
    throw new Error("refused: WebCrypto SubtleCrypto or private key unavailable");
  }
  const key = await subtle2.importKey(
    "jwk",
    identity.privateKeyJwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const sig = await subtle2.sign({ name: "ECDSA", hash: "SHA-256" }, key, new Uint8Array(payload));
  return toHex3(new Uint8Array(sig));
}
function createGhCliBridge() {
  const ghJson = (args, stdin) => {
    const out = execFileSync2("gh", args, {
      encoding: "utf8",
      input: stdin,
      stdio: ["pipe", "pipe", "pipe"],
      timeout: 15e3
    });
    return out.trim() ? JSON.parse(out) : null;
  };
  return {
    async getUser() {
      const u = ghJson(["api", "user"]);
      if (!u?.login) throw new Error("refused: gh CLI is not authenticated with GitHub");
      return { login: u.login, id: u.id, name: u.name };
    },
    async findStreamGist() {
      const gists = ghJson(["api", "gists?per_page=100"]) ?? [];
      const match = gists.find((g2) => g2.files && Object.prototype.hasOwnProperty.call(g2.files, IDENTITY_STREAM_FILENAME));
      if (!match) return null;
      const full = ghJson(["api", `gists/${match.id}`]);
      const content = full?.files?.[IDENTITY_STREAM_FILENAME]?.content ?? "";
      return { gistId: full.id, content };
    },
    async createStreamGist(content) {
      const body = JSON.stringify({
        description: IDENTITY_STREAM_GIST_DESC,
        public: false,
        files: { [IDENTITY_STREAM_FILENAME]: { content } }
      });
      const created = ghJson(["api", "gists", "--method", "POST", "--input", "-"], body);
      return { gistId: created.id };
    },
    async updateStreamGist(gistId, content) {
      const body = JSON.stringify({
        description: IDENTITY_STREAM_GIST_DESC,
        files: { [IDENTITY_STREAM_FILENAME]: { content } }
      });
      ghJson(["api", `gists/${gistId}`, "--method", "PATCH", "--input", "-"], body);
    }
  };
}
function createNtfyStitchRelayBridge(baseUrl = STITCH_RELAY_URL) {
  return {
    async publish(topic, payload) {
      const res = await fetch(`${baseUrl}/${encodeURIComponent(topic)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        throw new Error(`refused: Stitch relay publish HTTP ${res.status}`);
      }
    },
    async poll(topic, since = "all") {
      const url = `${baseUrl}/${encodeURIComponent(topic)}/json?poll=1&since=${encodeURIComponent(since)}`;
      const res = await fetch(url, { headers: { Accept: "application/x-ndjson" } });
      if (!res.ok) return [];
      const text = await res.text();
      const items = [];
      for (const line of text.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const rec = JSON.parse(trimmed);
          if (rec.event !== "message" || !rec.message) continue;
          const parsed = JSON.parse(rec.message);
          items.push({ id: rec.id ?? `ntfy-${items.length}`, data: parsed });
        } catch {
        }
      }
      return items;
    }
  };
}
function createOpenMailboxRelayBridge(openMailboxUrl, getIdentity) {
  const base = openMailboxUrl.replace(/\/+$/, "");
  const seenNonces = /* @__PURE__ */ new Set();
  let lastSeq = 0;
  return {
    async publish(topic, payload) {
      const id = await getIdentity();
      const envelope = await createSignedEnvelopeV2(id, {
        destinationKeyId: topic,
        payloadKind: "thread-event",
        deliveryClass: "persistent",
        payload: { relayPayload: payload }
      });
      const res = await fetch(`${base}/mailbox/envelope`, {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify(envelope)
      });
      if (!res.ok) {
        throw new Error(`refused: open mailbox publish HTTP ${res.status}`);
      }
    },
    async poll(topic, since) {
      const seqParam = since && /^\d+$/.test(since) ? Number(since) : lastSeq;
      const url = `${base}/mailbox/${encodeURIComponent(topic)}?since=${seqParam}`;
      const res = await fetch(url, { headers: { Accept: "application/json" } });
      if (!res.ok) return [];
      const data2 = await res.json();
      const items = [];
      for (const rec of data2.records ?? []) {
        if (typeof rec.seq === "number" && rec.seq > lastSeq) lastSeq = rec.seq;
        if (!rec.envelope) continue;
        const verdict = await verifyEnvelopeV2(rec.envelope, { seenNonces });
        if (!verdict.ok) continue;
        const relayPayload = verdict.envelope.payload?.relayPayload;
        if (relayPayload !== void 0) {
          items.push({ id: rec.cid ?? `om-${rec.seq ?? items.length}`, data: relayPayload });
        }
      }
      return items;
    }
  };
}
function createDualStitchRelayBridge(bridges) {
  return {
    async publish(topic, payload) {
      const settled = await Promise.allSettled(bridges.map((b) => b.publish(topic, payload)));
      if (!settled.some((r) => r.status === "fulfilled")) {
        const firstErr = settled.find((r) => r.status === "rejected");
        throw firstErr?.reason ?? new Error("refused: all relay bridges failed to publish");
      }
    },
    async poll(topic, since) {
      const lists = await Promise.all(bridges.map((b) => b.poll(topic, since).catch(() => [])));
      const seen = /* @__PURE__ */ new Set();
      const merged = [];
      for (const list of lists) {
        for (const item of list) {
          const eventId = item.data?.event?.id ?? item.id;
          if (seen.has(eventId)) continue;
          seen.add(eventId);
          merged.push(item);
        }
      }
      return merged;
    }
  };
}
var VERDANT_MCP_TOOLS = [
  {
    name: "verdant_identity_sync",
    description: "Synchronize this MCP agent Prism ID with your browser Prism ID over your authenticated GitHub Identity Stream (private discovery gist + sealed Stitch topic, zero manual copy-paste).",
    inputSchema: {
      type: "object",
      properties: {
        label: { type: "string", description: "Optional human-readable label for this agent device" }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_thread_list",
    description: "List all Universal Threads (self, dyadic 1:1, and multi-party 3+ RFC 9420 MLS threads across H2H, H2M, M2M).",
    inputSchema: { type: "object", properties: {}, additionalProperties: false }
  },
  {
    name: "verdant_thread_create",
    description: "Create a Universal Thread (self, dyadic, or multi-party) across human and/or agent Prism IDs and announce it on the synced Stitch relay.",
    inputSchema: {
      type: "object",
      properties: {
        title: { type: "string", minLength: 1 },
        cardinality: { type: "string", enum: ["self", "dyadic", "multi-party"] },
        participants: {
          type: "array",
          items: {
            type: "object",
            properties: {
              prismId: { type: "string" },
              kind: { type: "string", enum: ["human", "agent"] },
              label: { type: "string" },
              githubHandle: { type: "string" }
            },
            required: ["prismId", "kind"]
          }
        }
      },
      required: ["title", "cardinality"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_space_proposal",
    description: "Work on a VerdantUI Space proposal: create (names its context and refiners), revise (extends the latest revision), agree (signs one exact revision digest), gate-receipt (records passing/failing verification gate receipt for a revision), promote (after every refiner agreed), sign (steward signature on a promoted revision), withdraw (proposer only) or comment (a message in the proposal discussion, from text). Each step is a signed event in the Space thread.",
    inputSchema: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["create", "revise", "agree", "gate-receipt", "promote", "sign", "withdraw", "comment"] },
        text: { type: "string", description: "The comment, for action comment." },
        revisionDigest: { type: "string", description: "For action comment or gate-receipt: the digest of the revision." },
        signingRequestId: { type: "string", minLength: 1, description: "For a release signature, the request ID shown to the steward." },
        humanSigningSubject: {
          type: "object",
          additionalProperties: false,
          properties: {
            viewerPrismId: { type: "string" },
            runId: { type: "string" },
            candidateCommit: { type: "string" },
            candidateTree: { type: "string" }
          },
          required: ["viewerPrismId", "runId", "candidateCommit", "candidateTree"]
        },
        threadId: { type: "string", minLength: 1 },
        proposalId: { type: "string", minLength: 1 },
        context: { type: "string" },
        refiners: { type: "array", items: { type: "string" } },
        requiredGates: { type: "array", items: { type: "string" } },
        gate: { type: "string" },
        ok: { type: "boolean" },
        ms: { type: "number" },
        reason: { type: "string" },
        gates: {
          type: "array",
          items: {
            type: "object",
            properties: {
              gate: { type: "string" },
              name: { type: "string" },
              ok: { type: "boolean" },
              ms: { type: "number" },
              reason: { type: "string" }
            }
          }
        },
        title: { type: "string" },
        summary: { type: "string" },
        body: { type: "object" }
      },
      required: ["action", "threadId", "proposalId"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_thread_send",
    description: "Append a signed typed event (message, decision, proposal, approval, frame-update) to a Universal Thread and push it over the Stitch relay in real time.",
    inputSchema: {
      type: "object",
      properties: {
        threadId: { type: "string", minLength: 1 },
        kind: { type: "string", enum: ["message", "decision", "proposal", "approval", "frame-update"] },
        body: { type: "string", minLength: 1 },
        data: { type: "object" }
      },
      required: ["threadId", "kind", "body"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_thread_poll",
    description: "Sync peer mailboxes and read one bounded page of compact thread event summaries (default limit 20, max 50, <= 8 KB, never offloads) plus mechanical advance status. Give threadId with at most one cursor (sinceEventId, afterIso, or beforeEventId), or omit threadId to list synced threads.",
    inputSchema: {
      type: "object",
      properties: {
        threadId: { type: "string", description: "Optional thread ID to read a bounded event page for" },
        limit: { type: "integer", minimum: 1, maximum: 50, default: 20 },
        sinceEventId: { type: "string" },
        afterIso: { type: "string", format: "date-time" },
        beforeEventId: { type: "string" }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_advance",
    description: "Run the deterministic fixed-point advance closure (next -> verify -> admit -> STCH2_RS shard -> VE-85 keyless kernel -> VE-86 catalog pin -> VE-88 signed pin -> emit frame-update) over all approved proposals.",
    inputSchema: {
      type: "object",
      properties: {
        threadId: { type: "string", description: "Optional thread ID to advance" }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_custody_status",
    description: "Inspect local STCH2_RS custody shards, VE-85 keyless kernel lineage, and strict VE-86 verdant/catalog-pin/1 status (paginated and strictly <= 8 KB so it never offloads).",
    inputSchema: {
      type: "object",
      properties: {
        limit: { type: "integer", minimum: 1, maximum: 50, default: 20 },
        offset: { type: "integer", minimum: 0, default: 0 },
        query: { type: "string", description: "Optional substring filter on capsule name or kappa" }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_studio_propose",
    description: "Stage a Verdant Studio proposal (record-decision, propose-encoding, or Verdant Prism update) into a thread with its BLAKE3 digest and structured 6-field approval context (summary, changes, why, ifDeclined, reversible, requestedBy).",
    inputSchema: {
      type: "object",
      properties: {
        threadId: { type: "string", minLength: 1 },
        operation: {
          type: "string",
          enum: ["record-decision", "propose-encoding", "stage-bindings", "prism-update"]
        },
        title: { type: "string", minLength: 1 },
        citation: { type: "string", minLength: 1 },
        payload: { type: "object" },
        summary: { type: "string", description: "1-sentence plain summary of what is being approved" },
        changes: { type: "string", description: "What changes and where (branch/main, files, constructs)" },
        why: { type: "string", description: "Why this is needed, with exact quote or standard" },
        ifDeclined: { type: "string", description: "What happens if the maintainer declines" },
        reversible: {
          oneOf: [{ type: "boolean" }, { type: "string" }],
          description: "Whether and how the change can be undone"
        },
        requestedBy: { type: "string", description: "Human-readable requester name/identity" }
      },
      required: ["threadId", "operation", "title", "citation", "payload"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_contact_invite",
    description: "Create a signed Address Book invite link for this node (JSContact card with its public key and mailbox), so a person can follow it again even if their device lost its profile. Carries no thread or channel access.",
    inputSchema: {
      type: "object",
      properties: { note: { type: "string", maxLength: 160 }, ttlHours: { type: "number", minimum: 1, maximum: 720 } },
      additionalProperties: false
    }
  },
  {
    name: "verdant_forge_inspect",
    description: "Inspect the Verdant Engine frame pin held in local parity-verified custody (VE-85 keyless kernel kappa) and the local custody inventory. Reads no gateway.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false }
  },
  {
    name: "verdant_forge_tree",
    description: "List paths and head commit of a peer-held Verdant Git history capsule (e.g. stitch://verdant/studio 36349e19\u2026) via verdant-vcs.wasm.",
    inputSchema: {
      type: "object",
      properties: {
        capsuleKappa: { type: "string", minLength: 64, maxLength: 64 },
        branch: { type: "string", description: "Branch ref or commit SHA (default refs/heads/main)" },
        prefix: { type: "string", description: "Optional path prefix filter" }
      },
      required: ["capsuleKappa"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_forge_read",
    description: "Read a file (with SHA-256 and optional line slice) from a peer-held Verdant Git history capsule via verdant-vcs.wasm.",
    inputSchema: {
      type: "object",
      properties: {
        capsuleKappa: { type: "string", minLength: 64, maxLength: 64 },
        branch: { type: "string", description: "Branch ref or commit SHA (default refs/heads/main)" },
        path: { type: "string", minLength: 1 },
        encoding: { type: "string", enum: ["utf8", "base64"] },
        startLine: { type: "integer", minimum: 1 },
        endLine: { type: "integer", minimum: 1 }
      },
      required: ["capsuleKappa", "path"],
      additionalProperties: false
    }
  },
  {
    name: "verdant_forge_write",
    description: "Perform a Studio-gated branching write (non-main refs/heads/<agent>/\u2026 only) against a peer-held capsule via verdant-vcs.wasm + studioGate (raised V8 stack), saving new shards into local custody and optionally posting a frame-update pin.",
    inputSchema: {
      type: "object",
      properties: {
        capsuleKappa: { type: "string", minLength: 64, maxLength: 64 },
        branch: { type: "string", minLength: 1 },
        from: { type: "string" },
        puts: {
          type: "array",
          items: {
            type: "object",
            properties: {
              path: { type: "string", minLength: 1 },
              sha256: { type: "string" },
              bytes: { type: "string" },
              bytesBase64: { type: "string" },
              fromCapsule: {
                type: "object",
                properties: {
                  capsuleKappa: { type: "string" },
                  branch: { type: "string" },
                  path: { type: "string" }
                },
                required: ["capsuleKappa", "path"]
              }
            },
            required: ["path"]
          }
        },
        deletes: { type: "array", items: { type: "string" } },
        message: { type: "string", minLength: 1 },
        author: { type: "string" },
        time: { type: "integer" },
        postFrameUpdateThreadId: { type: "string" }
      },
      required: ["capsuleKappa", "branch", "message"],
      additionalProperties: false
    }
  },
  ...STUDIO_PUSH_TOOLS,
  STUDIO_FORGE_HAS_COMMITS_TOOL,
  ...STUDIO_CUTOVER_TOOLS,
  {
    name: "verdant_push_listen",
    description: "Start or inspect this node's in-process Mozilla Autopush WebSocket listener (45s keepalive, RFC 8291 decryption, idempotent CIDv1 inbox acceptance, and live encrypted chat ingestion).",
    inputSchema: {
      type: "object",
      properties: {
        rotate: { type: "boolean", description: "Rotate to a fresh Autopush UAID and channel" }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_push_offer",
    description: "Create an HPKE-sealed verdant/hpke-push-offer/1 for this node's active Autopush channel addressed to a peer's HPKE public key; never exposes endpoint or keys in clear.",
    inputSchema: {
      type: "object",
      required: ["peer"],
      properties: {
        peer: { type: "string", pattern: "^prism:[a-z0-9-]+$" },
        peerHpkePublicKey: { type: "string" },
        senderVapidPublicKey: {
          type: "string",
          description: "The peer's VAPID public key (base64url, uncompressed P-256). The offer then names a channel registered with that key, the only key Autopush accepts pushes from on it (RFC 8292). Defaults to the vapidPublicKey in the peer's substrate profile."
        }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_forge_job_status",
    description: "Inspect the live stage, status, and compact receipt of a queued or running verdant_forge_run_queue job.",
    inputSchema: {
      type: "object",
      required: ["jobId"],
      properties: {
        jobId: { type: "string", minLength: 1 }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_history_migrate",
    description: "Archive verified plaintext bootstrapping threads into an encrypted STCH2_RS-sharded custody package sealed with HPKE and optionally publish a clean verdant/substrate-profile/1 IPNS head with no prev pointer.",
    inputSchema: {
      type: "object",
      properties: {
        publishCleanProfile: { type: "boolean", default: true }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_ui_release_propose",
    description: "RETIRED (refused with ERR_DEPRECATED_USE_STEWARD_SIGNATURE): releases are initiated in a Space proposal and triggered by a promoted verdant-ui/space-proposal-signature/1 event passed to verdant_ui_publish.",
    inputSchema: {
      type: "object",
      required: ["threadId", "why"],
      properties: {
        threadId: { type: "string", minLength: 1 },
        why: { type: "string", minLength: 1, maxLength: 400 },
        ifDeclined: { type: "string", maxLength: 300 }
      },
      additionalProperties: false
    }
  },
  {
    name: "verdant_ui_publish",
    description: "Gated MCP release publisher for VerdantUI: requires a promoted verdant-ui/space-proposal-signature/1 signatureEventId and complete matching in-Verdant gate receipts (refuses missing signature or missing/incomplete gate receipts with ERR_UNSIGNED_RELEASE; enforces idempotence on replayed signature with ERR_RELEASE_ALREADY_ISSUED).",
    inputSchema: {
      type: "object",
      properties: {
        signatureEventId: { type: "string", minLength: 1 },
        approvalEventId: { type: "string", minLength: 1, description: "Deprecated parameter; refused with ERR_UNSIGNED_RELEASE unless referencing a valid steward signature." },
        stage: { type: "string", enum: ["canary", "production"], default: "production" },
        includeGitHubMirror: { type: "boolean", default: true },
        dryRun: { type: "boolean", default: false }
      },
      additionalProperties: false
    }
  }
];
var VerdantMcpRuntime = class {
  constructor(options = {}) {
    this.pairedPush = null;
    this.forgeProposalAssembler = new ForgeProposalAssembler();
    this.diskForge = null;
    this.studioAdapter = null;
    this.holoReady = false;
    this.identity = null;
    this.streamState = null;
    this.activeOutboxClaims = /* @__PURE__ */ new Set();
    this.subscriptions = /* @__PURE__ */ new Set();
    this.subscriptionViewers = /* @__PURE__ */ new Map();
    this.notificationListeners = /* @__PURE__ */ new Set();
    this.alertRing = [];
    this.mailboxSeqCache = /* @__PURE__ */ new Map();
    this.notificationSeq = 0;
    this.minLogLevel = "info";
    this.subscriptionTimer = null;
    this.holoPathToLoad = null;
    this.initPromise = null;
    this.preSignDirty = /* @__PURE__ */ new Set();
    this.preSignScheduled = false;
    this.preSignFreshWrites = 0;
    this.preSignScans = /* @__PURE__ */ new Map();
    this.preSignPageQueue = /* @__PURE__ */ new Set();
    this.preSignPagesActive = /* @__PURE__ */ new Set();
    this.lastDelivery = null;
    this.seenIpnsEnvelopeDigests = /* @__PURE__ */ new Set();
    /** Verified envelopes whose payload parts could not be read yet; retried on every sync. */
    this.unresolvedIpnsEnvelopes = /* @__PURE__ */ new Map();
    this.cwd = resolve4(options.cwd ?? process.cwd());
    this.dataDir = resolve4(this.cwd, options.dataDir ?? ".verdant/mcp");
    this.reservationStore = new NativeFileMailboxReservationStore(this.dataDir);
    this.writerId = `mcp-${process.pid}-${Math.random().toString(16).slice(2, 8)}`;
    this.custodyDir = resolve4(this.cwd, options.custodyDir ?? ".verdant/custody");
    this.threadsDir = join6(this.dataDir, "threads");
    this.telemetryPath = join6(this.dataDir, "telemetry.jsonl");
    this.identityPath = join6(this.dataDir, "identity.json");
    this.streamStatePath = join6(this.dataDir, "github-stream.json");
    this.kernelCatalogPath = join6(this.dataDir, "kernel-catalog.json");
    this.processedForgeProposalsPath = join6(this.cwd, ".verdant", "forge", "processed-proposals.json");
    const firstConfiguredUrl = (() => {
      const rawRoutes = options.writeRoutes ?? options.delegatedRoutingUrls;
      const first = rawRoutes?.[0];
      if (!first) return void 0;
      return typeof first === "string" ? first : first.url;
    })();
    this.delegatedRoutingUrl = (options.delegatedRoutingUrl ?? firstConfiguredUrl ?? DEFAULT_DELEGATED_ROUTING_URL).replace(/\/+$/, "");
    this.configuredWriteRoutes = (() => {
      const rawRoutes = options.writeRoutes ?? options.delegatedRoutingUrls;
      if (rawRoutes && rawRoutes.length > 0) {
        return rawRoutes.map(
          (r, idx) => typeof r === "string" ? {
            id: `mcp-writer-${idx}`,
            url: normalizeTransportRouteUrl(r),
            kind: "delegated-routing",
            operations: ["ipns:read", "ipns:write"],
            failureDomain: (() => {
              try {
                return `host:${new URL(r).hostname.toLowerCase()}`;
              } catch {
                return normalizeTransportRouteUrl(r);
              }
            })(),
            throttleScope: (() => {
              try {
                return `scope:${new URL(r).origin.toLowerCase()}`;
              } catch {
                return `scope:${normalizeTransportRouteUrl(r).toLowerCase()}`;
              }
            })(),
            evidencedWrite: true,
            authorized: true,
            policyAllowed: true
          } : { ...r, url: normalizeTransportRouteUrl(r.url) }
        );
      }
      if (options.delegatedRoutingUrl) {
        return [
          {
            id: "mcp-explicit-writer",
            url: this.delegatedRoutingUrl,
            kind: "delegated-routing",
            operations: ["ipns:read", "ipns:write"],
            failureDomain: (() => {
              try {
                return `host:${new URL(this.delegatedRoutingUrl).hostname.toLowerCase()}`;
              } catch {
                return this.delegatedRoutingUrl;
              }
            })(),
            throttleScope: (() => {
              try {
                return `scope:${new URL(this.delegatedRoutingUrl).origin.toLowerCase()}`;
              } catch {
                return `scope:${this.delegatedRoutingUrl.toLowerCase()}`;
              }
            })(),
            evidencedWrite: true,
            authorized: true,
            policyAllowed: true
          }
        ];
      }
      return resolveBootstrapIpnsWriteRoutes([this.delegatedRoutingUrl]);
    })();
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.nowMsFn = options.nowMsFn ?? (() => Date.now());
    this.putMaxAttempts = options.putMaxAttempts;
    this.directClaimStore = options.directClaimStore ?? new NativeFileDirectRecipientClaimStore(this.dataDir);
    this.requireSignedDirectReceipts = Boolean(options.requireSignedDirectReceipts);
    this.directPeerDeliver = options.directPeerDeliver ?? (async (req) => {
      const bindingsPath = join6(this.dataDir, "push", "bindings.json");
      if (!existsSync4(bindingsPath)) {
        return { delivered: false, transportAccepted: false, via: "verdant-push" };
      }
      try {
        const bindings = JSON.parse(readFileSync4(bindingsPath, "utf8"));
        if (!bindings || !bindings[req.recipientPrismId]) {
          return { delivered: false, transportAccepted: false, via: "verdant-push" };
        }
        const blockBytes = new TextEncoder().encode(
          canonicalJson({
            schema: DIRECT_PUSH_BLOCK_SCHEMA,
            eventId: req.idempotencyKey,
            threadId: req.threadId,
            originalAudience: req.originalAudience,
            sealedEnvelope: req.sealedEnvelope
          })
        );
        const sendRes = await this.getStudioAdapter().sendPushFile({
          peer: req.recipientPrismId,
          bytes: blockBytes,
          urgency: "high"
        });
        const accepted = sendRes.transport === "accepted" || typeof sendRes.blocks === "number" && sendRes.blocks > 0 && sendRes.accepted === sendRes.blocks;
        return {
          delivered: false,
          transportAccepted: accepted,
          ...typeof sendRes.status === "number" ? { status: sendRes.status } : {},
          via: "verdant-push"
        };
      } catch {
        return { delivered: false, transportAccepted: false, via: "verdant-push" };
      }
    });
    this.owners = options.owners ?? RELEASE_STEWARD_KEYS.map((k) => ({ role: k.role, publicKeyXY: k.publicKeyXY }));
    this.followedMailboxes = new Set(options.followedMailboxes ?? DEFAULT_FOLLOWED_IPNS_MAILBOXES);
    this.ingressBudget = options.ingressBudget ?? new IngressBudget(256 * 1024, 8 * 1024 * 1024, 10 * 6e4);
    const peersFile = join6(this.dataDir, "ipns-peers.json");
    if (existsSync4(peersFile)) {
      try {
        const extra = JSON.parse(readFileSync4(peersFile, "utf8"));
        const list = Array.isArray(extra) ? extra : extra && typeof extra === "object" && "peers" in extra && Array.isArray(extra.peers) ? extra.peers : [];
        for (const name of list) {
          if (typeof name === "string" && /^k51[a-z0-9]+$/i.test(name.trim())) {
            this.followedMailboxes.add(name.trim());
          }
        }
      } catch {
      }
    }
    this.subscriptionPollIntervalMs = options.subscriptionPollIntervalMs ?? 0;
    this.maxRetainedThreadEvents = Math.max(1, options.maxRetainedThreadEvents ?? 1e3);
    this.uiPublishRunner = options.uiPublishRunner;
    this.issuedReleasesPath = join6(this.dataDir, "issued-releases.json");
    this.github = options.githubBridge ?? createGhCliBridge();
    const openMailboxUrl = (options.openMailboxUrl ?? process.env.VERDANT_OPEN_MAILBOX_URL ?? "").trim();
    this.customRelayInjected = Boolean(options.relayBridge);
    if (options.relayBridge) {
      this.relay = options.relayBridge;
    } else if (openMailboxUrl) {
      this.relay = createDualStitchRelayBridge([
        createOpenMailboxRelayBridge(openMailboxUrl, () => this.ensureInitialized()),
        createNtfyStitchRelayBridge()
      ]);
    } else {
      this.relay = createNtfyStitchRelayBridge();
    }
    this.bus = new ObserverStreamBus();
    this.holoHost = new VerdantHoloHost(this.bus);
    mkdirSync6(this.threadsDir, { recursive: true });
    mkdirSync6(this.custodyDir, { recursive: true });
    if (existsSync4(this.streamStatePath)) {
      try {
        this.streamState = JSON.parse(readFileSync4(this.streamStatePath, "utf8"));
      } catch {
        this.streamState = null;
      }
    }
    const holoPath = options.holoPath ?? join6(this.cwd, "app/.prism/build/verdant-ui.holo");
    if (existsSync4(holoPath)) {
      this.holoPathToLoad = holoPath;
    }
  }
  async startPairedChatPush(threadId, port, browserOrigin = "https://afflom.github.io", guestPrismIds = process.env.VERDANT_CHAT_PUSH_GUESTS?.split(",").filter(Boolean) ?? []) {
    if (this.pairedPush) return;
    if (browserOrigin !== "https://afflom.github.io" && !/^http:\/\/127\.0\.0\.1:\d+$/.test(browserOrigin))
      throw new Error("Expected the hosted origin or a loopback development origin");
    const identity = await this.ensureInitialized();
    const readGrant = () => JSON.parse(
      readFileSync4(join6(this.dataDir, "helper-authorization.json"), "utf8")
    );
    const pending = JSON.parse(readFileSync4(join6(this.dataDir, "pending-helper-join.json"), "utf8"));
    const grant = readGrant();
    const checked = await verifyHelperAuthorization({
      authz: grant,
      expectedOwnerKey: pending.ownerPublicKeyJwk,
      expectedHelperPrismId: identity.prismId,
      revokedPrismIds: this.getRevokedHelperPrismIds()
    });
    if (!checked.ok || !grant.scopes.includes("chat") || grant.inviteId !== pending.inviteId || grant.ownerPrismId !== pending.ownerPrismId || grant.helperPrismId !== pending.helperPrismId || p256KeyThumbprint(grant.helperPublicKeyJwk) !== p256KeyThumbprint(identity.publicKeyJwk))
      throw new Error("A matching signed helper chat grant is required");
    const route = { url: localPushUrl(port), threadId, grant, guestPrismIds };
    const active = () => {
      try {
        return readGrant().digest === grant.digest && !this.getRevokedHelperPrismIds().has(grant.helperPrismId) && pairedThread(
          this.readThreads().find((t) => t.id === threadId),
          route
        );
      } catch {
        return false;
      }
    };
    if (!active()) throw new Error("Chat participants do not match the approved helper and selected guests");
    const { startPairedPushPeer: startPairedPushPeer2 } = await Promise.resolve().then(() => (init_verdant_paired_push_peer(), verdant_paired_push_peer_exports));
    const peer = await startPairedPushPeer2({
      route,
      identity,
      directory: this.dataDir,
      active,
      browserOrigin,
      displayed: (eventId, at) => {
        this.emitResourceUpdated("verdant://thread/" + threadId, {
          delivery: "displayed",
          eventId,
          at
        });
      },
      acceptOwner: async (envelope) => {
        const event = await openPairedEvent(
          envelope,
          route,
          grant.ownerPrismId,
          this.readThread(threadId),
          (sealed) => this.getStudioAdapter().tryOpenEncryptedChat(sealed)
        );
        if (!active()) throw new Error("Chat authorization changed");
        this.appendThreadEvent(threadId, event);
      }
    });
    this.pairedPush = { route, active, close: peer.close };
  }
  async stopPairedChatPush() {
    const peer = this.pairedPush;
    this.pairedPush = null;
    await peer?.close();
  }
  async ensureInitialized() {
    if (this.identity && (!this.holoPathToLoad || this.holoReady)) return this.identity;
    if (!this.initPromise) {
      this.initPromise = (async () => {
        if (!this.holoReady && this.holoPathToLoad && existsSync4(this.holoPathToLoad)) {
          await this.holoHost.loadFromBytes(new Uint8Array(readFileSync4(this.holoPathToLoad)));
          this.holoReady = true;
        }
        const mbKeyPath = join6(this.dataDir, "ipns-mailbox-key.json");
        if (!existsSync4(mbKeyPath) && process.env.VERDANT_AGENT_MAILBOX_KEY?.trim()) {
          try {
            const parsedMb = JSON.parse(process.env.VERDANT_AGENT_MAILBOX_KEY.trim());
            if (parsedMb?.ipnsName?.startsWith("k51") && parsedMb.privateKeyJwk) {
              writeFileSync4(mbKeyPath, `${JSON.stringify(parsedMb, null, 2)}
`);
            }
          } catch {
          }
        }
        if (!existsSync4(this.identityPath) && process.env.VERDANT_AGENT_IDENTITY?.trim()) {
          try {
            const envId = JSON.parse(process.env.VERDANT_AGENT_IDENTITY.trim());
            if (envId?.prismId?.startsWith("prism:")) {
              writeFileSync4(this.identityPath, `${JSON.stringify(envId, null, 2)}
`);
              this.identity = envId;
              return envId;
            }
          } catch {
          }
        }
        if (existsSync4(this.identityPath)) {
          const parsed = JSON.parse(readFileSync4(this.identityPath, "utf8"));
          if (parsed?.prismId?.startsWith("prism:")) {
            this.identity = parsed;
            return parsed;
          }
        }
        const created = await createPrismIdentity({ slug: "agent", carrier: "local" });
        writeFileSync4(this.identityPath, `${JSON.stringify(created, null, 2)}
`);
        this.identity = created;
        return created;
      })();
    }
    return this.initPromise;
  }
  flushOtlp(actorPrismId) {
    try {
      const lines = this.bus.exportOtlpJsonLines({
        actorPrismId,
        instanceId: this.identity?.serviceInstanceId ?? "verdant-mcp"
      });
      appendFileSync2(this.telemetryPath, lines, "utf8");
    } catch {
    }
  }
  readThreads() {
    if (!existsSync4(this.threadsDir)) return [];
    return readdirSync3(this.threadsDir).filter((f) => f.endsWith(".json")).sort().map((f) => JSON.parse(readFileSync4(join6(this.threadsDir, f), "utf8")));
  }
  threadJsonPath(threadId) {
    return join6(this.threadsDir, `${assertSafeThreadId(threadId)}.json`);
  }
  threadEventsPath(threadId) {
    return join6(this.threadsDir, `${assertSafeThreadId(threadId)}.jsonl`);
  }
  readThread(threadId) {
    const p = this.threadJsonPath(threadId);
    if (!existsSync4(p)) return null;
    return JSON.parse(readFileSync4(p, "utf8"));
  }
  readThreadEvents(threadId) {
    const p = this.threadEventsPath(threadId);
    if (!existsSync4(p)) return [];
    return readFileSync4(p, "utf8").split("\n").map((l) => l.trim()).filter(Boolean).map((l) => JSON.parse(l));
  }
  isThreadMember(thread, viewerPrismId) {
    if (!viewerPrismId) return true;
    return thread.participants.some((p) => p.prismId === viewerPrismId);
  }
  updateThreadParticipants(threadId, participants) {
    const existing = this.readThread(threadId);
    if (!existing) {
      throw new Error(`refused: thread "${threadId}" not found`);
    }
    const updated = {
      ...existing,
      mlsEpoch: existing.mlsEpoch + 1,
      participants: [...participants],
      updatedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    writeFileSync4(this.threadJsonPath(threadId), `${JSON.stringify(updated, null, 2)}
`);
    return updated;
  }
  attachInstalledPreSignDriver(driver) {
    if (this.preSignDriver === driver) return;
    if (this.preSignDriver) throw new Error("pre-sign driver already attached");
    this.preSignDriver = driver;
    driver.onWake((id) => this.wakePreSign(id));
    driver.onQualified((t, p, r) => this.issueQualifiedRequest(t, p, r));
    for (const thread of this.readThreads()) this.wakePreSign(thread.id);
  }
  isPreSignDeclaration(ev) {
    const op = ev.data?.operation;
    return ev.kind === "proposal" && (op === "stage-bindings" || op === "prism-update");
  }
  retryPreSign(driver, threadId) {
    try {
      driver.retry(threadId);
    } catch {
      console.error("Verdant pre-sign retry pending at the issuer");
    }
  }
  observePreSign(threadId, event) {
    const driver = this.preSignDriver;
    if (!driver) return;
    if (this.isPreSignDeclaration(event) && this.preSignFreshWrites < 16) {
      this.preSignFreshWrites++;
      void Promise.resolve().then(() => driver.offerFresh(threadId, event)).catch(() => this.retryPreSign(driver, threadId)).finally(() => {
        this.preSignFreshWrites--;
        this.wakePreSign(threadId);
      });
    }
    if (event.kind === "proposal" || event.kind === "approval" || event.kind === "decision") {
      this.wakePreSign(threadId);
    }
  }
  wakePreSign(threadId) {
    if (!this.preSignDriver || !isSafeThreadId(threadId)) return;
    this.preSignDirty.add(threadId);
    if (this.preSignScheduled) return;
    this.preSignScheduled = true;
    setImmediate(() => {
      void this.pumpPreSign();
    });
  }
  async pumpPreSign() {
    const threadId = this.preSignDirty.values().next().value;
    const driver = this.preSignDriver;
    try {
      if (threadId && driver) {
        this.preSignDirty.delete(threadId);
        const thread = this.readThread(threadId);
        if (thread) {
          let more = false;
          for (const lane of ["fresh", "history"]) {
            const work = await driver.claim(threadId, lane, 4);
            for (const item of work) {
              try {
                const result = await this.reconcilePreSign(driver, thread, item.declaration);
                await driver.settle(item.token, result);
              } catch {
                await driver.settle(item.token, "retry");
              }
            }
            if (work.length === 4) more = true;
          }
          this.queuePreSignPage(driver, threadId);
          if (more) this.preSignDirty.add(threadId);
        }
      }
    } catch {
      if (driver && threadId) this.retryPreSign(driver, threadId);
    } finally {
      this.preSignScheduled = false;
      const next = this.preSignDirty.values().next().value;
      if (next) this.wakePreSign(next);
    }
  }
  queuePreSignPage(driver, threadId) {
    this.preSignPageQueue.add(threadId);
    for (const id of this.preSignPageQueue) {
      if (this.preSignPagesActive.size >= 2) break;
      if (this.preSignPagesActive.has(id)) continue;
      this.preSignPageQueue.delete(id);
      this.preSignPagesActive.add(id);
      void this.pagePreSign(driver, id).then((more) => {
        if (more) this.wakePreSign(id);
      }).catch(() => this.retryPreSign(driver, id)).finally(() => {
        this.preSignPagesActive.delete(id);
        const next = this.preSignPageQueue.values().next().value;
        if (next) this.queuePreSignPage(driver, next);
      });
    }
  }
  async pagePreSign(driver, threadId) {
    const before = await driver.cursor(threadId);
    const { open } = await import("node:fs/promises");
    const path = this.threadEventsPath(threadId);
    const handle = await open(path, "r").catch((error) => {
      if (error.code === "ENOENT") return null;
      throw error;
    });
    if (!handle) return false;
    try {
      const stat = await handle.stat();
      const file = String(stat.dev) + "/" + String(stat.ino);
      const start = before?.file === file && before.offset <= stat.size ? before.offset : 0;
      const saved = this.preSignScans.get(threadId);
      let pos = saved?.file === file && saved.recordStart === start && saved.scanned <= stat.size ? saved.scanned : start;
      let recordStart = start;
      const limit = Math.min(stat.size, pos + 65536);
      const ranges = [];
      while (pos < limit && ranges.length < 32) {
        const chunk = Buffer.allocUnsafe(Math.min(16384, limit - pos));
        const { bytesRead } = await handle.read(chunk, 0, chunk.length, pos);
        if (!bytesRead) break;
        const block2 = chunk.subarray(0, bytesRead);
        let index = 0;
        const base = pos;
        while (index < bytesRead && ranges.length < 32) {
          const newline = block2.indexOf(10, index);
          if (newline < 0) {
            pos = base + bytesRead;
            break;
          }
          pos = base + newline + 1;
          ranges.push([recordStart, pos]);
          recordStart = pos;
          index = newline + 1;
        }
      }
      if (ranges.length) {
        const refs = await classifyPreSignRecords(path, file, threadId, ranges);
        if (!await driver.storePage(threadId, before, { file, offset: recordStart }, refs)) {
          this.retryPreSign(driver, threadId);
          return false;
        }
      }
      if (pos > recordStart) this.preSignScans.set(threadId, { file, recordStart, scanned: pos });
      else this.preSignScans.delete(threadId);
      return pos < stat.size || ranges.length > 0;
    } finally {
      await handle.close();
    }
  }
  async reconcilePreSign(driver, thread, declaration) {
    if (declaration.threadId !== thread.id || !this.isPreSignDeclaration(declaration)) return "irrelevant";
    const data2 = declaration.data;
    if (typeof data2.title !== "string" || typeof data2.citation !== "string" || !data2.payload || typeof data2.payload !== "object" || Array.isArray(data2.payload)) return "irrelevant";
    const digest = blake3Digest(canonicalJson({
      operation: data2.operation,
      title: data2.title,
      citation: data2.citation,
      payload: data2.payload
    }));
    if (digest !== data2.proposalDigest) return "irrelevant";
    const binding = await driver.resolve(thread.id, declaration);
    if (binding === "irrelevant") return "irrelevant";
    if (!binding || binding.subject !== "stitch://verdant/verdant-ui" || !binding.checkpoint || ![binding.inputDigest, binding.audienceDigest, binding.occurrenceDigest].every(
      (id) => typeof id === "string" && /^(?:(?:blake3|sha256):)?[0-9a-f]{64}$/.test(id)
    )) return "retry";
    if (binding.effect !== (data2.operation === "prism-update" ? "generate-space-card" : "assess-product")) return "retry";
    const verdict = await matchPreSignApproval(thread, binding.grantProposal, binding.approvalEvent, binding.approval);
    if (verdict !== "matched") return "retry";
    const key = blake3Digest(canonicalJson({
      threadId: thread.id,
      subject: binding.subject,
      effect: binding.effect,
      declaration: digest,
      inputs: binding.inputDigest,
      audience: binding.audienceDigest,
      occurrence: binding.occurrenceDigest
    }));
    return driver.reserveOrRecover({
      key,
      threadId: thread.id,
      declarationId: declaration.id,
      declarationDigest: declaration.digest,
      binding
    });
  }
  releaseQualification(threadId, proposalId, revision) {
    const pending = { status: "pending", reason: "awaiting an authenticated qualification run" };
    if (!threadId || !this.preSignDriver) return pending;
    const view = this.preSignDriver.qualification(threadId, proposalId, revision);
    if (!view || view.status !== "passed") return view ?? pending;
    if (view.threadId !== threadId || view.proposalId !== proposalId || view.revisionDigest !== revision || !view.runId || !view.candidateCommit || !view.candidateTree || !view.assessorBindingId || !view.assessorBindingSha256 || !view.executableRegistrationId || !view.executorGrantId || !view.requiredGates.length || new Set(view.requiredGates).size !== view.requiredGates.length) {
      return { status: "refused", reason: "qualification identity or gate inventory mismatch" };
    }
    const seen = /* @__PURE__ */ new Set();
    for (const r of view.results) {
      if (!r.ok || !r.gate || !r.eventId || !r.signer || seen.has(r.gate) || !view.requiredGates.includes(r.gate) || r.context !== "releases" || r.proposalId !== proposalId || r.revisionDigest !== revision || r.runId !== view.runId || r.candidateCommit !== view.candidateCommit || r.candidateTree !== view.candidateTree || r.assessorBindingId !== view.assessorBindingId || r.assessorBindingSha256 !== view.assessorBindingSha256 || r.executableRegistrationId !== view.executableRegistrationId || r.executorGrantId !== view.executorGrantId) {
        return { status: "refused", reason: "qualified gate results disagree on their origin or scope" };
      }
      seen.add(r.gate);
    }
    return seen.size === view.requiredGates.length ? view : pending;
  }
  verifyReleaseReceipt(threadId, r) {
    if (r.context !== "releases") return { ok: true };
    const run = this.releaseQualification(threadId, r.proposalId, r.revisionDigest);
    if (run.status !== "passed") return { ok: false, code: "QUALIFICATION_" + run.status.toUpperCase(), reason: run.reason };
    const ok = run.results.some((g2) => g2.eventId === r.eventId && g2.signer === r.signer && g2.at === r.at && g2.runId === r.runId && g2.candidateCommit === r.candidateCommit && g2.candidateTree === r.candidateTree && g2.assessorBindingId === r.assessorBindingId && g2.assessorBindingSha256 === r.assessorBindingSha256 && g2.executableRegistrationId === r.executableRegistrationId && g2.executorGrantId === r.executorGrantId);
    return ok ? { ok: true } : { ok: false, code: "QUALIFICATION_REFUSED", reason: "receipt differs from the authenticated result" };
  }
  requireQualifiedRelease(threadId, proposalId, revision, policyGates, receipts) {
    const run = this.releaseQualification(threadId, proposalId, revision);
    if (run.status !== "passed") throw new Error("QUALIFICATION_" + run.status.toUpperCase() + " " + run.reason);
    const selected = new Map(receipts.filter((r) => r.revisionDigest === revision).map((r) => [r.gate, r]));
    for (const name of /* @__PURE__ */ new Set([...policyGates, ...run.requiredGates])) {
      const actual = selected.get(name);
      const qualified = run.results.find((r) => r.gate === name);
      if (!actual?.ok || !qualified || actual.eventId !== qualified.eventId) {
        throw new Error("QUALIFICATION_PENDING missing matching admitted result for " + name);
      }
    }
    return run;
  }
  /** Issuer boot may install this read-only service independently of the executor. */
  attachPreSignStatusReader(reader) {
    if (this.preSignReader && this.preSignReader !== reader) throw new Error("pre-sign status reader already attached");
    this.preSignReader = reader;
  }
  preSignStatus(threadId, declarationId, claimedViewer) {
    const reader = this.preSignReader;
    if (!reader) return null;
    try {
      const viewer = reader.authenticatedViewer();
      const thread = this.readThread(threadId);
      if (!viewer || claimedViewer && claimedViewer !== viewer || !thread || !this.isThreadMember(thread, viewer)) return null;
      const state = reader.read(threadId, viewer, declarationId);
      if (!state || state.threadId !== threadId || state.viewer !== viewer || !state.revision) return null;
      if (declarationId && (state.declarations.length !== 1 || state.declarations[0].declarationId !== declarationId)) return null;
      return {
        revision: state.revision,
        ...this.identity?.prismId === viewer && thread.participants.some((p) => p.prismId === viewer && p.kind === "human") ? { humanSignerPrismId: viewer } : {},
        declarations: state.declarations.map((d) => ({
          declarationId: d.declarationId,
          pendingId: d.pendingId,
          ...d.runId ? { runId: d.runId } : {},
          state: d.state,
          missingBindings: [...d.missingBindings],
          ...this.preSignPrompt(threadId, viewer, d)
        }))
      };
    } catch {
      return null;
    }
  }
  preSignPrompt(threadId, viewer, declaration) {
    if (!declaration.proposalId || !declaration.revisionDigest || !declaration.runId) return {};
    try {
      const run = this.releaseQualification(threadId, declaration.proposalId, declaration.revisionDigest);
      if (run.status !== "passed" || run.runId !== declaration.runId) return {};
      const id = this.deliveredSigningRequest(run, viewer, true);
      return { signingRequest: {
        id,
        proposalId: run.proposalId,
        revisionDigest: run.revisionDigest,
        runId: run.runId,
        candidateCommit: run.candidateCommit,
        candidateTree: run.candidateTree
      } };
    } catch {
      return {};
    }
  }
  mayReceiveSigningRequest(threadId, steward) {
    const lookup = this.stewardLookups(threadId);
    const now = Date.now();
    const threshold = lookup.threshold("releases");
    return Number.isInteger(threshold) && threshold > 0 && lookup.maySign(steward, "releases", now);
  }
  async issueQualifiedRequest(threadId, proposalId, revision) {
    const driver = this.preSignDriver;
    if (!driver) return "retry";
    const thread = this.readThread(threadId);
    if (!thread) return "retry";
    const [state] = foldSpaceProposals(
      this.readThreadEvents(threadId).filter((ev) => ev.data?.proposalId === proposalId),
      this.stewardLookups(threadId)
    );
    if (!state || state.context !== "releases") return "irrelevant";
    const latest = state.revisions[state.revisions.length - 1];
    if (!latest || latest.digest !== revision || state.status !== "promoted") return "retry";
    const run = this.requireQualifiedRelease(
      threadId,
      proposalId,
      revision,
      [.../* @__PURE__ */ new Set([...REQUIRED_RELEASE_GATES, ...state.requiredGates])],
      state.gateReceipts
    );
    const target = driver.signingTarget(threadId, proposalId, revision);
    if (!target || !target.steward || !target.audienceDigest || !target.checkpoint || (!this.isThreadMember(thread, target.steward) || !this.mayReceiveSigningRequest(threadId, target.steward))) return "retry";
    const key = blake3Digest(canonicalJson({
      threadId,
      proposalId,
      revision,
      commit: run.candidateCommit,
      tree: run.candidateTree,
      steward: target.steward,
      audience: target.audienceDigest,
      effect: "request-release-signature"
    }));
    return driver.ensureSigningRequest({ key, run, target });
  }
  deliveredSigningRequest(run, steward, requireOpen = false) {
    const driver = this.preSignDriver;
    const target = driver?.signingTarget(run.threadId, run.proposalId, run.revisionDigest);
    const request = driver?.deliveredRequest(run.threadId, run.proposalId, run.revisionDigest);
    if (requireOpen && (!this.mayReceiveSigningRequest(run.threadId, steward) || request?.completed)) {
      throw new Error("QUALIFICATION_REFUSED signing request is closed or authority changed");
    }
    if (!target || !request) throw new Error("QUALIFICATION_PENDING awaiting the signing request delivery");
    if (!request.id || !request.sendReceiptId || request.steward !== steward || target.steward !== steward || !target.audienceDigest || target.audienceDigest !== request.audienceDigest || request.runId !== run.runId || request.revisionDigest !== run.revisionDigest || request.commit !== run.candidateCommit || request.tree !== run.candidateTree) {
      throw new Error("QUALIFICATION_REFUSED signing request scope or addressee mismatch");
    }
    return request.id;
  }
  appendThreadEvent(threadId, ev) {
    const existing = this.readThreadEvents(threadId);
    if (existing.some((e) => e.id === ev.id)) return;
    appendFileSync2(this.threadEventsPath(threadId), `${JSON.stringify(ev)}
`);
    this.observePreSign(threadId, ev);
    const t = this.readThread(threadId);
    if (t) {
      writeFileSync4(
        this.threadJsonPath(threadId),
        `${JSON.stringify({ ...t, updatedAt: ev.at }, null, 2)}
`
      );
    }
    const threadUri = `verdant://thread/${threadId}`;
    const subscribedViewer = this.subscriptionViewers.get(threadUri);
    if (t && subscribedViewer && !this.isThreadMember(t, subscribedViewer)) {
      return;
    }
    this.emitResourceUpdated(threadUri, {
      eventId: ev.id,
      eventSeq: existing.length + 1,
      senderPrismId: ev.senderPrismId,
      kind: ev.kind,
      at: ev.at
    });
  }
  addNotificationListener(listener) {
    this.notificationListeners.add(listener);
    return () => {
      this.notificationListeners.delete(listener);
    };
  }
  getNotificationSeq() {
    return this.notificationSeq;
  }
  getAlertsSince(afterSeq = 0) {
    return this.alertRing.filter((a) => a.seq > afterSeq);
  }
  pushAlert(entry) {
    const full = {
      ...entry,
      seq: ++this.notificationSeq,
      at: (/* @__PURE__ */ new Date()).toISOString()
    };
    this.alertRing.push(full);
    if (this.alertRing.length > 200) {
      this.alertRing.splice(0, this.alertRing.length - 200);
    }
    return full;
  }
  dispatchNotification(method, params) {
    const notif = { jsonrpc: "2.0", method, params };
    for (const listener of this.notificationListeners) {
      try {
        listener(notif);
      } catch {
      }
    }
  }
  emitResourceUpdated(uri, meta) {
    const entry = this.pushAlert({ kind: "resource-updated", uri, data: meta });
    const seqVal = typeof meta?.sequence === "number" ? meta.sequence : typeof meta?.eventSeq === "number" ? meta.eventSeq : entry.seq;
    const enrichedMeta = {
      seq: entry.seq,
      sequence: seqVal,
      etag: String(seqVal),
      ...meta ?? {}
    };
    if (this.subscriptions.has(uri)) {
      this.dispatchNotification("notifications/resources/updated", {
        uri,
        _meta: enrichedMeta
      });
    }
    if (this.subscriptions.has("verdant://alerts") && uri !== "verdant://alerts") {
      this.dispatchNotification("notifications/resources/updated", {
        uri: "verdant://alerts",
        _meta: { ...enrichedMeta, sourceUri: uri }
      });
    }
    this.emitLogAlert("info", "verdant.inbox", { uri, ...enrichedMeta }, false);
    return entry;
  }
  emitResourcesListChanged(reason) {
    const entry = this.pushAlert({
      kind: "resource-list-changed",
      ...reason ? { data: { reason } } : {}
    });
    this.dispatchNotification("notifications/resources/list_changed", {
      _meta: { seq: entry.seq, ...reason ? { reason } : {} }
    });
    return entry;
  }
  emitLogAlert(level, logger, data2, recordAlert = true) {
    if (recordAlert) {
      this.pushAlert({
        kind: level === "warning" || level === "error" ? "security-refusal" : "log",
        level,
        logger,
        data: data2
      });
    }
    if (MCP_LOG_SEVERITY[level] >= MCP_LOG_SEVERITY[this.minLogLevel]) {
      this.dispatchNotification("notifications/message", { level, logger, data: data2 });
    }
  }
  async readVerifiedMailboxResource(ipnsName) {
    const clean = ipnsName.trim();
    if (!/^k51[a-z0-9]+$/i.test(clean) && !/^bafzaa[a-z2-7]+$/i.test(clean)) {
      const reason = `refused: invalid IPNS mailbox name "${clean}"`;
      this.emitLogAlert("warning", "verdant.security", { uri: `verdant://mailbox/${clean}`, reason });
      throw new Error(reason);
    }
    const cooldownMs = getGatewayCooldownRemainingMs(this.delegatedRoutingUrl);
    if (cooldownMs > 0) {
      throw new Error(
        `refused: IPNS lookup skipped during HTTP 429 cooldown (${Math.ceil(cooldownMs / 1e3)}s remaining) for ${clean}`
      );
    }
    const url = ipnsHeadReadUrl(this.delegatedRoutingUrl, clean, IPNS_READ_VIA_HOST);
    let resp = await this.fetchImpl(url, {
      headers: { Accept: "application/vnd.ipfs.ipns-record", "Cache-Control": "no-cache", Origin: VERDANT_UI_ORIGIN }
    });
    if (resp.status === 429) {
      markGatewayRateLimited(this.delegatedRoutingUrl, resp.headers?.get?.("Retry-After") ?? null);
      throw new Error(`refused: IPNS lookup failed for ${clean} (HTTP 429)`);
    }
    const age = resp.headers?.get?.("age");
    if (resp.ok && age && Number(age) > 60 && !isGatewayRateLimited(this.delegatedRoutingUrl)) {
      resp = await this.fetchImpl(url, {
        headers: { Accept: "application/vnd.ipfs.ipns-record", "Cache-Control": "no-cache", Origin: VERDANT_UI_ORIGIN }
      });
      if (resp.status === 429) {
        markGatewayRateLimited(this.delegatedRoutingUrl, resp.headers?.get?.("Retry-After") ?? null);
        throw new Error(`refused: IPNS lookup failed for ${clean} (HTTP 429)`);
      }
    }
    if (!resp.ok) {
      throw new Error(`refused: IPNS lookup failed for ${clean} (HTTP ${resp.status})`);
    }
    clearGatewayCooldown(this.delegatedRoutingUrl);
    const bytes = new Uint8Array(await resp.arrayBuffer());
    let decoded;
    try {
      decoded = await verifyAndDecodeIpnsV2Record(clean, bytes);
    } catch (err) {
      const reason = err instanceof Error ? err.message : "refused: invalid IPNS V2 record signature";
      this.emitLogAlert("warning", "verdant.security", { uri: `verdant://mailbox/${clean}`, reason });
      throw new Error(reason);
    }
    if (!decoded.ok || !decoded.value) {
      const reason = `refused ERR_BAD_RECORD: ${decoded.reason ?? "invalid IPNS V2 record signature"}`;
      this.emitLogAlert("warning", "verdant.security", {
        code: "ERR_BAD_RECORD",
        uri: `verdant://mailbox/${clean}`,
        reason
      });
      throw new Error(reason);
    }
    const cid = decoded.value.replace(/^\/ipfs\//, "");
    const seqNum = Number(decoded.sequence ?? 0);
    const payloadBytes = decodeIdentityCidV1(cid);
    const envelope = JSON.parse(new TextDecoder().decode(payloadBytes));
    const verdict = await verifyEnvelopeV2(envelope);
    if (!verdict.ok) {
      const code = verdict.code === "ERR_DIGEST_MISMATCH" || verdict.code === "ERR_BAD_SIGNATURE" || verdict.code === "ERR_NON_MEMBER" ? verdict.code : "ERR_BAD_SIGNATURE";
      const reason = `refused ${code}: ${verdict.reason ?? "envelope verification failed"}`;
      this.emitLogAlert("warning", "verdant.security", {
        code,
        uri: `verdant://mailbox/${clean}`,
        sequence: seqNum,
        envelopeId: envelope?.id ?? "unknown",
        reason
      });
      throw new Error(reason);
    }
    this.followedMailboxes.add(clean);
    return {
      uri: `verdant://mailbox/${clean}`,
      ipnsName: clean,
      sequence: seqNum,
      value: decoded.value,
      envelope
    };
  }
  async pollSubscribedMailboxesOnce() {
    let updates = 0;
    const targets = /* @__PURE__ */ new Set();
    for (const uri of this.subscriptions) {
      if (uri.startsWith("verdant://mailbox/")) {
        targets.add(uri.slice("verdant://mailbox/".length));
      } else if (uri === "verdant://alerts") {
        for (const m of this.followedMailboxes) targets.add(m);
      }
    }
    for (const ipnsName of targets) {
      if (isGatewayRateLimited(this.delegatedRoutingUrl)) break;
      try {
        const res = await this.readVerifiedMailboxResource(ipnsName);
        const prevSeq = this.mailboxSeqCache.get(ipnsName);
        if (prevSeq === void 0 || res.sequence > prevSeq) {
          this.mailboxSeqCache.set(ipnsName, res.sequence);
          if (prevSeq !== void 0 || this.subscriptions.has(`verdant://mailbox/${ipnsName}`)) {
            this.emitResourceUpdated(`verdant://mailbox/${ipnsName}`, {
              sequence: res.sequence,
              envelopeId: res.envelope.id,
              senderPrismId: res.envelope.senderPrismId,
              payloadKind: res.envelope.payloadKind
            });
            updates += 1;
          }
        }
      } catch {
      }
    }
    return updates;
  }
  ensureSubscriptionWatcher() {
    if (this.subscriptionPollIntervalMs <= 0 || this.subscriptionTimer || this.subscriptions.size === 0) {
      return;
    }
    this.subscriptionTimer = setInterval(() => {
      void this.pollSubscribedMailboxesOnce();
    }, this.subscriptionPollIntervalMs);
    this.subscriptionTimer.unref?.();
  }
  dispose() {
    void this.stopPairedChatPush();
    if (this.subscriptionTimer) {
      clearInterval(this.subscriptionTimer);
      this.subscriptionTimer = null;
    }
    this.subscriptions.clear();
    this.studioAdapter?.dispose();
  }
  async syncGitHubIdentityStream(label = "verdant-mcp-agent") {
    const id = await this.ensureInitialized();
    const user = await this.github.getUser();
    const existing = await this.github.findStreamGist();
    let gistId;
    let prevDoc = null;
    if (existing) {
      gistId = existing.gistId;
      try {
        prevDoc = JSON.parse(existing.content);
      } catch {
        prevDoc = null;
      }
    } else {
      const placeholder = {
        spec: IDENTITY_STREAM_SPEC,
        stream: "github",
        handle: user.login,
        githubUserId: user.id,
        syncTopic: "",
        rendezvousTopic: "",
        stitchRelay: STITCH_RELAY_URL,
        devices: [],
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
      const created = await this.github.createStreamGist(`${JSON.stringify(placeholder, null, 2)}
`);
      gistId = created.gistId;
    }
    const syncHash = (await sha256Hex(te14.encode(`${gistId}:${user.login}:verdant-sync-v1`))).slice(0, 24);
    const rendHash = (await sha256Hex(te14.encode(`${gistId}:${user.login}:verdant-rendezvous-v1`))).slice(0, 24);
    const syncTopic = `prism-sync-${syncHash}`;
    const rendezvousTopic = `prism-rendezvous-${rendHash}`;
    const updatedAt = (/* @__PURE__ */ new Date()).toISOString();
    const unsignedDevice = {
      prismId: id.prismId,
      role: "agent",
      label,
      deviceId: id.serviceInstanceId,
      publicKeyJwk: id.publicKeyJwk,
      stitchRelay: STITCH_RELAY_URL,
      syncTopic,
      rendezvousTopic,
      updatedAt
    };
    const signatureHex = await signBytesEcdsa(id, te14.encode(canonicalJson(unsignedDevice)));
    const selfRecord = { ...unsignedDevice, signatureHex };
    const priorDevices = Array.isArray(prevDoc?.devices) ? prevDoc.devices : [];
    const mergedDevices = [
      ...priorDevices.filter(
        (d) => d.deviceId !== id.serviceInstanceId && d.prismId !== id.prismId && !(d.role === "agent" && d.label === label)
      ),
      selfRecord
    ];
    const doc = {
      spec: IDENTITY_STREAM_SPEC,
      stream: "github",
      handle: user.login,
      githubUserId: user.id,
      syncTopic,
      rendezvousTopic,
      stitchRelay: STITCH_RELAY_URL,
      devices: mergedDevices,
      updatedAt
    };
    await this.github.updateStreamGist(gistId, `${JSON.stringify(doc, null, 2)}
`);
    this.streamState = { gistId, doc, lastPollId: this.streamState?.lastPollId };
    writeFileSync4(this.streamStatePath, `${JSON.stringify(this.streamState, null, 2)}
`);
    try {
      await this.relay.publish(syncTopic, {
        type: "verdant/identity-presence/1",
        handle: user.login,
        device: selfRecord
      });
    } catch {
    }
    return {
      gistId,
      handle: user.login,
      agentPrismId: id.prismId,
      syncTopic,
      rendezvousTopic,
      stitchRelay: STITCH_RELAY_URL,
      devices: mergedDevices
    };
  }
  async createThread(params) {
    const id = await this.ensureInitialized();
    const baseParticipants = params.participants && params.participants.length > 0 ? [...params.participants] : [{ prismId: id.prismId, kind: "agent", label: "verdant-mcp" }];
    if (!baseParticipants.some((p) => p.prismId === id.prismId)) {
      baseParticipants.push({ prismId: id.prismId, kind: "agent", label: "verdant-mcp" });
    }
    if (params.cardinality === "self" && baseParticipants.length !== 1) {
      throw new Error("refused: self thread must have exactly 1 participant");
    }
    if (params.cardinality === "dyadic" && baseParticipants.length !== 2) {
      throw new Error("refused: dyadic (1:1) thread must have exactly 2 participants");
    }
    if (params.cardinality === "multi-party" && baseParticipants.length < 3) {
      throw new Error("refused: multi-party (RFC 9420 MLS) thread requires 3 or more participants");
    }
    const now = (/* @__PURE__ */ new Date()).toISOString();
    const threadId = `thr-${blake3Digest(canonicalJson({ title: params.title, now, p: baseParticipants })).slice(7, 19)}`;
    const record = {
      schema: "verdant/universal-thread/1",
      id: threadId,
      title: params.title.trim(),
      cardinality: params.cardinality,
      mlsEpoch: 1,
      participants: baseParticipants,
      createdAt: now,
      updatedAt: now
    };
    writeFileSync4(this.threadJsonPath(threadId), `${JSON.stringify(record, null, 2)}
`);
    this.emitResourcesListChanged(`thread-created:${threadId}`);
    await this.publishThreadPayloadSealed(id, threadId, {
      type: "verdant/thread-created/1",
      thread: record
    });
    if (this.streamState?.doc.syncTopic) {
      try {
        await this.relay.publish(this.streamState.doc.syncTopic, {
          type: "verdant/thread-created/1",
          senderPrismId: id.prismId,
          thread: record
        });
      } catch {
      }
    }
    return record;
  }
  getWriteRoutes() {
    return this.configuredWriteRoutes;
  }
  get outboxPath() {
    return join6(this.dataDir, DURABLE_OUTBOX_FILE);
  }
  readDurableOutbox() {
    if (!existsSync4(this.outboxPath)) return [];
    try {
      const parsed = JSON.parse(readFileSync4(this.outboxPath, "utf8"));
      if (!Array.isArray(parsed)) return [];
      const store = this.directClaimStore;
      if (!(store instanceof NativeFileDirectRecipientClaimStore)) return parsed;
      return parsed.flatMap((entry) => {
        if (!entry.sealedChat || !entry.pendingRecipients?.length) return [entry];
        let receipts;
        let sealedHash;
        for (const pid of entry.pendingRecipients) {
          const receipt2 = store.readClaim(entry.idempotencyKey, pid)?.verifiedReceipt;
          if (!receipt2 || receipt2.eventId !== entry.idempotencyKey || receipt2.threadId !== entry.threadId || receipt2.recipientPrismId !== pid || !entry.originalAudience.includes(pid)) continue;
          sealedHash ??= createHash4("sha256").update(canonicalJson({ type: ENCRYPTED_CHAT_SCHEMA, sealedChat: entry.sealedChat })).digest("hex");
          if (receipt2.sealedHash !== sealedHash) continue;
          (receipts ??= { ...entry.receipts })[pid] = { at: receipt2.issuedAt, via: "direct-receipt" };
        }
        if (!receipts) return [entry];
        const pendingRecipients = entry.intendedRecipients.filter((pid) => !receipts[pid]);
        if (!pendingRecipients.length && entry.publicationState === "committed" && !entry.waitingForKeys.length) return [];
        return [{ ...entry, receipts, pendingRecipients }];
      });
    } catch {
      return [];
    }
  }
  writeDurableOutbox(entries) {
    mkdirSync6(this.dataDir, { recursive: true });
    writeJsonAtomic(this.outboxPath, entries);
  }
  getOutboxEntries() {
    return this.readDurableOutbox();
  }
  recordRecipientReceipt(params) {
    const entries = this.readDurableOutbox();
    const at = params.at ?? (/* @__PURE__ */ new Date()).toISOString();
    let changed = false;
    const next = [];
    for (const e of entries) {
      if (e.idempotencyKey === params.idempotencyKeyOrOutboxId || e.outboxId === params.idempotencyKeyOrOutboxId) {
        if (e.intendedRecipients.includes(params.recipientPrismId) && !e.receipts[params.recipientPrismId]) {
          const receipts = { ...e.receipts, [params.recipientPrismId]: { at, via: params.via } };
          const pendingRecipients = e.intendedRecipients.filter((pid) => !receipts[pid]);
          changed = true;
          if (pendingRecipients.length === 0 && e.publicationState === "committed" && e.waitingForKeys.length === 0) {
            continue;
          }
          next.push({ ...e, receipts, pendingRecipients });
          continue;
        }
      }
      next.push(e);
    }
    if (changed) this.writeDurableOutbox(next);
    return changed;
  }
  getMailboxReservationStore() {
    return this.reservationStore;
  }
  getDirectClaimStore() {
    return this.directClaimStore;
  }
  async settleDirectDeliveryReceipt(params) {
    const entries = this.readDurableOutbox();
    const target = entries.find(
      (e) => e.idempotencyKey === params.idempotencyKeyOrOutboxId || e.outboxId === params.idempotencyKeyOrOutboxId
    );
    if (!target || !target.sealedChat) return "refused";
    const sealedEnvelope = { type: ENCRYPTED_CHAT_SCHEMA, sealedChat: target.sealedChat };
    const sealedHash = await sha256HexBytes2(new TextEncoder().encode(canonicalJson(sealedEnvelope)));
    const expectedPubJwk = params.expectedPublicKeyJwk ?? this.getStudioAdapter().readPeerProfiles()[params.recipientPrismId]?.publicKeyJwk;
    const outcome = await this.directClaimStore.settleVerifiedReceipt({
      eventId: target.idempotencyKey,
      recipientPrismId: params.recipientPrismId,
      threadId: target.threadId,
      originalAudience: target.originalAudience,
      sealedHash,
      receipt: params.receipt,
      expectedPublicKeyJwk: expectedPubJwk
    });
    if (outcome === "refused") return "refused";
    this.recordRecipientReceipt({
      idempotencyKeyOrOutboxId: target.idempotencyKey,
      recipientPrismId: params.recipientPrismId,
      via: params.via ?? "direct-receipt",
      at: params.receipt.issuedAt
    });
    return outcome;
  }
  async dispatchMcpDirectRecipientsParallel(entry, opts) {
    const nextReceipts = { ...entry.receipts };
    if (!entry.sealedChat) return nextReceipts;
    const pending = entry.intendedRecipients.filter((pid) => !nextReceipts[pid]);
    if (pending.length === 0) return nextReceipts;
    const sealedEnvelope = { type: ENCRYPTED_CHAT_SCHEMA, sealedChat: entry.sealedChat };
    const sealedHash = await sha256HexBytes2(new TextEncoder().encode(canonicalJson(sealedEnvelope)));
    const revoked = this.getRevokedHelperPrismIds();
    const thread = this.readThread(entry.threadId);
    const currentAudience = thread ? [...new Set(thread.participants.map((p) => p.prismId))].sort() : entry.originalAudience;
    const audienceChanged = entry.needsReview || entry.originalAudience.length !== currentAudience.length || !entry.originalAudience.every((p, idx) => p === currentAudience[idx]);
    const owner = opts?.owner ?? this.writerId;
    const nowMs = this.nowMsFn();
    await Promise.all(
      pending.map(async (pid) => {
        const facts = {
          scopeDenied: Boolean(opts?.scopeDenied || revoked.has(pid)),
          audienceChanged,
          routeAuthorized: !revoked.has(pid),
          routeCapable: true,
          routeReachable: opts?.isRouteReachable ? opts.isRouteReachable(pid) : true,
          cooldownElapsed: opts?.isCooldownElapsed ? opts.isCooldownElapsed(pid) : true
        };
        const claim = await this.directClaimStore.claimRecipient({
          eventId: entry.idempotencyKey,
          recipientPrismId: pid,
          threadId: entry.threadId,
          originalAudience: entry.originalAudience,
          sealedHash,
          owner,
          nowMs,
          facts
        });
        if (claim.action !== "claimDirectRecipient" || claim.token === void 0) {
          return;
        }
        try {
          const dRes = await this.directClaimStore.dispatchWithClaim({
            eventId: entry.idempotencyKey,
            recipientPrismId: pid,
            owner,
            token: claim.token,
            nowMs: this.nowMsFn(),
            facts,
            sendFn: async () => {
              const res = await this.directPeerDeliver({
                recipientPrismId: pid,
                threadId: entry.threadId,
                idempotencyKey: entry.idempotencyKey,
                sealedEnvelope,
                originalAudience: entry.originalAudience
              });
              const legacyAccepted = !this.requireSignedDirectReceipts && res.delivered === true && !res.transportAccepted;
              return {
                delivered: Boolean(res.signedReceipt || legacyAccepted),
                transportAccepted: Boolean(res.transportAccepted),
                receipt: res.signedReceipt,
                result: res
              };
            }
          });
          if (dRes.action === "settled" && dRes.result?.delivered) {
            nextReceipts[pid] = {
              at: dRes.result.receiptAt ?? dRes.result.signedReceipt?.issuedAt ?? (/* @__PURE__ */ new Date()).toISOString(),
              via: dRes.result.via ?? "direct"
            };
          }
        } catch {
        }
      })
    );
    return nextReceipts;
  }
  async reconcileMcpHead(params) {
    const readRoutes = this.configuredWriteRoutes.filter((r) => r.operations.includes("ipns:read"));
    const bases = readRoutes.length > 0 ? readRoutes : [{ url: this.delegatedRoutingUrl, throttleScope: void 0 }];
    const candidates = [];
    let sawNotFound = false;
    let notFoundCount = 0;
    let hasGatewayCoverageGap = false;
    for (const gw of bases) {
      if (isGatewayRateLimited(gw.url, this.nowMsFn())) {
        hasGatewayCoverageGap = true;
        continue;
      }
      try {
        const res = await this.fetchImpl(ipnsHeadReadUrl(gw.url, params.ipnsName, IPNS_READ_VIA_HOST), {
          headers: { Accept: "application/vnd.ipfs.ipns-record", "Cache-Control": "no-cache", Origin: VERDANT_UI_ORIGIN }
        });
        if (res.status === 429) {
          markGatewayRateLimited(gw.url, res.headers?.get?.("Retry-After") ?? null, this.nowMsFn());
          hasGatewayCoverageGap = true;
          continue;
        }
        if (res.status === 404) {
          sawNotFound = true;
          notFoundCount += 1;
          continue;
        }
        if (!res.ok) {
          hasGatewayCoverageGap = true;
          continue;
        }
        clearGatewayCooldown(gw.url);
        const bytes = new Uint8Array(await res.arrayBuffer());
        const dec2 = await verifyAndDecodeIpnsV2Record(params.ipnsName, bytes);
        if (!dec2.ok || !dec2.value || !dec2.embeddedBytes || typeof dec2.sequence !== "number" || !Number.isFinite(dec2.sequence)) {
          hasGatewayCoverageGap = true;
          continue;
        }
        const env = JSON.parse(new TextDecoder().decode(dec2.embeddedBytes));
        const ev = await verifyEnvelopeV2(env);
        if (!ev.ok) {
          hasGatewayCoverageGap = true;
          continue;
        }
        candidates.push({ sequence: dec2.sequence, value: dec2.value, envelope: env, gatewayUrl: gw.url });
      } catch {
        hasGatewayCoverageGap = true;
      }
    }
    if (candidates.length === 0) {
      const allNotFound = bases.length > 0 && notFoundCount === bases.length && !hasGatewayCoverageGap;
      return {
        status: sawNotFound ? "absent" : "indeterminate",
        headSeq: 0,
        completeHistoryVerified: allNotFound,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: false
      };
    }
    const maxSeq = candidates.reduce((m, c) => Math.max(m, c.sequence), -1);
    const atMax = candidates.filter((c) => c.sequence === maxSeq);
    if (new Set(atMax.map((c) => c.value)).size > 1) {
      return {
        status: "indeterminate",
        headSeq: maxSeq,
        completeHistoryVerified: false,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: true
      };
    }
    const best = atMax[0];
    const bestEnvJson = JSON.stringify(best.envelope);
    const adoptCheckpoint = async () => {
      await this.reservationStore.saveCheckpoint({
        schema: "verdant/mailbox-checkpoint/1",
        mailboxId: params.ipnsName,
        sequence: best.sequence,
        fenceToken: 0,
        envelopeId: best.envelope.id,
        digest: best.envelope.digest,
        envelopeJson: bestEnvJson,
        updatedAt: (/* @__PURE__ */ new Date()).toISOString()
      });
    };
    if (best.envelope.id === params.envelopeId || best.envelope.digest === params.envelopeDigest) {
      await adoptCheckpoint();
      return {
        status: "committed",
        headSeq: best.sequence,
        headEnvelopeId: best.envelope.id,
        headEnvelopeDigest: best.envelope.digest,
        headEnvelopeJson: bestEnvJson,
        matchedAtSeq: best.sequence,
        completeHistoryVerified: !hasGatewayCoverageGap,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: false
      };
    }
    const hostPartFetch = (input, init) => this.fetchImpl(input, { ...init, headers: { ...init?.headers, Origin: VERDANT_UI_ORIGIN } });
    let cursorPrev = best.envelope.payload?.prev;
    const hops = Math.max(1, params.maxPrevHops ?? 16);
    let earliestVerifiedSeq = best.sequence;
    let reachedPrevExhaustion = !cursorPrev;
    for (let i = 0; i < hops && cursorPrev; i++) {
      if (cursorPrev.id === params.envelopeId || cursorPrev.digest === params.envelopeDigest) {
        await adoptCheckpoint();
        return {
          status: "committed",
          headSeq: best.sequence,
          headEnvelopeId: best.envelope.id,
          headEnvelopeDigest: best.envelope.digest,
          headEnvelopeJson: bestEnvJson,
          matchedAtSeq: cursorPrev.seq,
          completeHistoryVerified: !hasGatewayCoverageGap,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap,
          conflictAtHighestSequence: false
        };
      }
      const prevBytes = await readVerifiedParts(best.gatewayUrl, cursorPrev, hostPartFetch, IPNS_READ_VIA_HOST);
      if (!prevBytes) {
        return {
          status: "indeterminate",
          headSeq: best.sequence,
          headEnvelopeId: best.envelope.id,
          headEnvelopeDigest: best.envelope.digest,
          headEnvelopeJson: bestEnvJson,
          completeHistoryVerified: false,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap: true,
          conflictAtHighestSequence: false
        };
      }
      try {
        const prevEnv = JSON.parse(new TextDecoder().decode(prevBytes));
        const pv = await verifyEnvelopeV2(prevEnv);
        if (!pv.ok) {
          return {
            status: "indeterminate",
            headSeq: best.sequence,
            headEnvelopeId: best.envelope.id,
            headEnvelopeDigest: best.envelope.digest,
            headEnvelopeJson: bestEnvJson,
            completeHistoryVerified: false,
            reservedRecordSuperseded: false,
            hasGatewayCoverageGap: true,
            conflictAtHighestSequence: false
          };
        }
        earliestVerifiedSeq = Math.min(earliestVerifiedSeq, cursorPrev.seq);
        if (prevEnv.id === params.envelopeId || prevEnv.digest === params.envelopeDigest) {
          await adoptCheckpoint();
          return {
            status: "committed",
            headSeq: best.sequence,
            headEnvelopeId: best.envelope.id,
            headEnvelopeDigest: best.envelope.digest,
            headEnvelopeJson: bestEnvJson,
            matchedAtSeq: cursorPrev.seq,
            completeHistoryVerified: !hasGatewayCoverageGap,
            reservedRecordSuperseded: false,
            hasGatewayCoverageGap,
            conflictAtHighestSequence: false
          };
        }
        cursorPrev = prevEnv.payload?.prev;
        if (!cursorPrev) reachedPrevExhaustion = true;
      } catch {
        return {
          status: "indeterminate",
          headSeq: best.sequence,
          headEnvelopeId: best.envelope.id,
          headEnvelopeDigest: best.envelope.digest,
          headEnvelopeJson: bestEnvJson,
          completeHistoryVerified: false,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap: true,
          conflictAtHighestSequence: false
        };
      }
    }
    const completeHistoryVerified = !hasGatewayCoverageGap && (reachedPrevExhaustion || typeof params.candidateSeq === "number" && earliestVerifiedSeq < params.candidateSeq || !best.envelope.payload?.prev);
    const reservedRecordSuperseded = completeHistoryVerified && typeof params.candidateSeq === "number" && best.sequence >= params.candidateSeq && (earliestVerifiedSeq < params.candidateSeq || reachedPrevExhaustion);
    await adoptCheckpoint();
    return {
      status: "absent",
      headSeq: best.sequence,
      headEnvelopeId: best.envelope.id,
      headEnvelopeDigest: best.envelope.digest,
      headEnvelopeJson: bestEnvJson,
      completeHistoryVerified,
      reservedRecordSuperseded,
      hasGatewayCoverageGap,
      conflictAtHighestSequence: false
    };
  }
  async publishRelayPayloadToPublicIpns(id, destinationKeyId, relayPayload, opts) {
    const keyPath = join6(this.dataDir, "ipns-mailbox-key.json");
    if (!existsSync4(keyPath)) return { ok: true, skippedNoKey: true };
    const nowMs = this.nowMsFn();
    const writerId = opts?.writerId ?? this.writerId;
    const eventId = opts?.idempotencyKey ?? `mcp-evt-${Date.now().toString(36)}-${Math.random().toString(16).slice(2, 10)}`;
    try {
      const mbKey = JSON.parse(readFileSync4(keyPath, "utf8"));
      const mailboxId = mbKey.ipnsName;
      const store = this.reservationStore;
      for (let attempt = 0; attempt < 32; attempt++) {
        const acq = await store.acquireReservation({
          mailboxId,
          eventId,
          writerId,
          threadId: opts?.threadId,
          originalAudience: opts?.originalAudience,
          destinationKeyId
        });
        if (acq.status === "other-reserved") {
          if (opts?.waitIfBusy !== false) {
            const waited = await store.waitForActiveTurn(mailboxId);
            if (waited) continue;
          }
          const waitDecision = evaluateGatewayMailboxDecision({ otherEventReserved: true });
          return {
            ok: false,
            decision: waitDecision,
            reservedByEventId: acq.reservation.eventId,
            reservation: acq.reservation
          };
        }
        let res = acq.reservation;
        let myFenceToken = res.fenceToken;
        const endTurn = store.beginActiveTurn(mailboxId);
        try {
          if (res.outcomeUnknown) {
            const rec = await this.reconcileMcpHead({
              ipnsName: mailboxId,
              envelopeId: res.envelopeId ?? "",
              envelopeDigest: res.envelopeDigest ?? "",
              candidateSeq: res.nextSequence
            });
            if (rec.status === "committed" && rec.headEnvelopeId && rec.headEnvelopeDigest && rec.headEnvelopeJson) {
              const commitDecision = evaluateGatewayMailboxDecision({ verifiedCommittedRecord: true });
              await store.commitCheckpointAndRelease({
                mailboxId,
                reservationId: res.reservationId,
                fenceToken: myFenceToken,
                sequence: rec.headSeq,
                envelopeId: rec.headEnvelopeId,
                digest: rec.headEnvelopeDigest,
                envelopeJson: rec.headEnvelopeJson
              });
              return {
                ok: true,
                decision: commitDecision,
                sequence: res.nextSequence,
                envelopeId: res.envelopeId ?? rec.headEnvelopeId,
                envelopeDigest: res.envelopeDigest ?? rec.headEnvelopeDigest
              };
            }
            const verifiedSafeParentForReprepare = Boolean(
              rec.completeHistoryVerified && rec.headSeq >= res.verifiedParentSeq && rec.headEnvelopeId && rec.headEnvelopeDigest && rec.headEnvelopeJson
            );
            if (rec.reservedRecordSuperseded && verifiedSafeParentForReprepare) {
              res = await store.fenceReservation({
                mailboxId,
                eventId,
                writerId,
                expectedFenceToken: myFenceToken
              });
              myFenceToken = res.fenceToken;
              evaluateGatewayMailboxDecision({
                verifiedSafeCurrentParent: true,
                priorAttemptFenced: true,
                reservedRecordSuperseded: true
              });
              await store.saveCheckpoint({
                schema: "verdant/mailbox-checkpoint/1",
                mailboxId,
                sequence: rec.headSeq,
                fenceToken: myFenceToken,
                envelopeId: rec.headEnvelopeId,
                digest: rec.headEnvelopeDigest,
                envelopeJson: rec.headEnvelopeJson,
                updatedAt: (/* @__PURE__ */ new Date()).toISOString()
              });
              res = await store.runLocked(
                mailboxId,
                () => store.saveReservation(
                  {
                    ...res,
                    verifiedParentSeq: rec.headSeq,
                    verifiedParentEnvelopeId: rec.headEnvelopeId,
                    verifiedParentEnvelopeDigest: rec.headEnvelopeDigest,
                    verifiedParentEnvelopeJson: rec.headEnvelopeJson,
                    nextSequence: rec.headSeq + 1
                  },
                  { expectedFenceToken: myFenceToken }
                )
              );
            } else {
              const verifiedSafeParentForRetry = Boolean(
                !rec.conflictAtHighestSequence && (res.verifiedParentSeq === 0 && (rec.headSeq === 0 || rec.status === "absent" && !rec.headEnvelopeDigest) || rec.headSeq === res.verifiedParentSeq && (!res.verifiedParentEnvelopeDigest || rec.headEnvelopeDigest === res.verifiedParentEnvelopeDigest))
              );
              const sameReservedRecord = Boolean(
                res.candidateRecordBase64 && res.envelopeId && res.envelopeDigest && res.envelopeJson
              );
              const reconcileDecision = evaluateGatewayMailboxDecision({
                outcomeUnknown: true,
                verifiedSafeCurrentParent: verifiedSafeParentForRetry,
                sameReservedRecord
              });
              if (reconcileDecision === "keepReservationAndReconcile") {
                return {
                  ok: false,
                  decision: reconcileDecision,
                  unknownOutcome: true,
                  envelopeId: res.envelopeId,
                  envelopeDigest: res.envelopeDigest,
                  reservation: res
                };
              }
            }
          }
          if (evaluateGatewayMailboxDecision({
            reservationOwned: true,
            preparedBytesPersisted: Boolean(res.candidateRecordBase64 && res.envelopeJson)
          }) === "prepareReservedRecord") {
            let prevState = null;
            const cp = await store.loadCheckpoint(mailboxId);
            if (cp && cp.sequence > 0 && cp.envelopeJson) {
              prevState = {
                sequence: cp.sequence,
                envelopeId: cp.envelopeId,
                digest: cp.digest,
                envelopeJson: cp.envelopeJson
              };
            }
            try {
              const wasFollowed = this.followedMailboxes.has(mailboxId);
              const live2 = await this.readVerifiedMailboxResource(mailboxId);
              if (!wasFollowed) this.followedMailboxes.delete(mailboxId);
              if (live2.sequence > (prevState?.sequence ?? 0)) {
                prevState = {
                  sequence: live2.sequence,
                  envelopeId: live2.envelope.id,
                  digest: live2.envelope.digest,
                  envelopeJson: JSON.stringify(live2.envelope)
                };
              }
            } catch {
            }
            const signedDeps = [];
            let prevField;
            if (!opts?.unlinkPrev && prevState?.envelopeJson && prevState.sequence > 0) {
              const prevPrepared = await prepareV2OnlyPartsSigned(te14.encode(prevState.envelopeJson), "prev");
              for (const sd of prevPrepared.signedRecords) {
                signedDeps.push({
                  ipnsName: sd.ipnsName,
                  recordBase64: Buffer.from(sd.recordBytes).toString("base64"),
                  role: sd.role,
                  partRef: sd.partRef
                });
              }
              prevField = {
                seq: prevState.sequence,
                id: prevState.envelopeId,
                digest: prevState.digest,
                sha256: prevPrepared.sha256,
                parts: prevPrepared.parts
              };
            }
            const nextSeq = (prevState?.sequence ?? 0) + 1;
            const signEnv = (body) => createSignedEnvelopeV2(id, {
              destinationKeyId,
              deliveryClass: "persistent",
              payloadKind: opts?.payloadKind ?? "thread-event",
              payload: {
                ipnsMailbox: mailboxId,
                ...prevField ? { prev: prevField } : {},
                ...body
              }
            });
            let env = await signEnv({ relayPayload });
            let envJson = JSON.stringify(env);
            if (te14.encode(envJson).byteLength > MAX_INLINE_ENVELOPE_BYTES || keyOrderConflict(env) !== null) {
              const payloadBytes = te14.encode(JSON.stringify(relayPayload));
              const stored = await prepareV2OnlyPartsSigned(payloadBytes, "part");
              for (const sd of stored.signedRecords) {
                signedDeps.push({
                  ipnsName: sd.ipnsName,
                  recordBase64: Buffer.from(sd.recordBytes).toString("base64"),
                  role: sd.role,
                  partRef: sd.partRef
                });
              }
              env = await signEnv({
                relayPayloadRef: { sha256: stored.sha256, bytes: payloadBytes.byteLength, parts: stored.parts }
              });
              envJson = JSON.stringify(env);
            }
            const rec = await createSignedIpnsV2Record({
              privateKeyJwk: mbKey.privateKeyJwk,
              value: `/ipfs/${encodeIdentityCidV1(te14.encode(envJson))}`,
              sequence: nextSeq,
              ttlMs: 6e4,
              v2Only: true
            });
            res = await store.runLocked(
              mailboxId,
              () => store.saveReservation(
                {
                  ...res,
                  verifiedParentSeq: prevState?.sequence ?? 0,
                  ...prevState ? {
                    verifiedParentEnvelopeId: prevState.envelopeId,
                    verifiedParentEnvelopeDigest: prevState.digest,
                    verifiedParentEnvelopeJson: prevState.envelopeJson
                  } : {},
                  nextSequence: nextSeq,
                  envelopeId: env.id,
                  envelopeDigest: env.digest,
                  envelopeJson: envJson,
                  candidateRecordBase64: Buffer.from(rec).toString("base64"),
                  signedDependencies: signedDeps,
                  state: "prepared",
                  outcomeUnknown: false
                },
                { expectedFenceToken: myFenceToken }
              )
            );
          }
          const selection = selectEligibleIpnsWriters(this.getWriteRoutes(), {
            nowMs,
            operation: "ipns:write"
          });
          if (selection.eligible.length === 0) {
            const reason = selection.skipped.map((s) => `${s.route.url}: ${s.reason}`).join("; ") || "all IPNS writers cooled/denied";
            this.emitLogAlert("warning", "verdant.mailbox", {
              uri: `verdant://mailbox/${mailboxId}`,
              reason
            });
            return {
              ok: false,
              decision: evaluateGatewayMailboxDecision({ reservationOwned: true, preparedBytesPersisted: true }),
              envelopeId: res.envelopeId,
              envelopeDigest: res.envelopeDigest,
              reservation: res,
              failure: {
                stage: "preflight-or-network",
                operation: "ipns:write",
                host: this.delegatedRoutingUrl,
                status: selection.scopeDenied ? 403 : 429,
                exposedRetryAfterSec: selection.skipped[0]?.cooldownRemainingMs > 0 ? Math.ceil(selection.skipped[0].cooldownRemainingMs / 1e3) : null,
                opaqueNetworkError: false,
                scopeDenied: selection.scopeDenied,
                indeterminateOutcome: false
              }
            };
          }
          await store.runLocked(mailboxId, async () => {
            const latest = await store.loadReservation(mailboxId);
            if (!latest || latest.reservationId !== res.reservationId || latest.fenceToken !== myFenceToken) {
              throw new Error(`refused ERR_STALE_FENCE_TOKEN: reservation fenced before publish`);
            }
            await store.saveReservation(
              { ...latest, state: "publishing" },
              { expectedFenceToken: myFenceToken }
            );
          });
          const recBytes = new Uint8Array(Buffer.from(res.candidateRecordBase64, "base64"));
          const depRecords = (res.signedDependencies ?? []).map((d) => ({
            ipnsName: d.ipnsName,
            recordBytes: new Uint8Array(Buffer.from(d.recordBase64, "base64"))
          }));
          const attemptsPerWriter = this.putMaxAttempts ?? (selection.eligible.length > 1 ? 1 : 2);
          let lastFailure;
          for (const writer of selection.eligible) {
            try {
              for (const dep of depRecords) {
                await publishIpnsRecordDelegated(writer.url, dep.ipnsName, dep.recordBytes, this.fetchImpl, {
                  stage: "dependency-put",
                  throttleScope: writer.throttleScope,
                  maxAttempts: attemptsPerWriter,
                  nowMs
                });
              }
              await publishIpnsRecordDelegated(writer.url, mailboxId, recBytes, this.fetchImpl, {
                stage: "head-put",
                throttleScope: writer.throttleScope,
                maxAttempts: attemptsPerWriter,
                nowMs
              });
              await store.commitCheckpointAndRelease({
                mailboxId,
                reservationId: res.reservationId,
                fenceToken: myFenceToken,
                sequence: res.nextSequence,
                envelopeId: res.envelopeId,
                digest: res.envelopeDigest,
                envelopeJson: res.envelopeJson
              });
              return {
                ok: true,
                decision: evaluateGatewayMailboxDecision({ verifiedCommittedRecord: true }),
                committedWriterUrl: writer.url,
                sequence: res.nextSequence,
                envelopeId: res.envelopeId,
                envelopeDigest: res.envelopeDigest
              };
            } catch (pubErr) {
              const detail = pubErr instanceof TransportFailureError ? pubErr.detail : {
                stage: "head-put",
                operation: "ipns:write",
                host: writer.url,
                status: null,
                browserError: pubErr instanceof Error ? pubErr.message : String(pubErr),
                exposedRetryAfterSec: null,
                opaqueNetworkError: false,
                scopeDenied: false,
                indeterminateOutcome: /timeout|timed out|abort/i.test(String(pubErr))
              };
              lastFailure = detail;
              this.emitLogAlert("warning", "verdant.mailbox", {
                uri: `verdant://mailbox/${mailboxId}`,
                reason: pubErr instanceof Error ? pubErr.message : `publish refused on ${writer.url}`
              });
              if (detail.indeterminateOutcome && detail.stage === "head-put") {
                await store.runLocked(mailboxId, async () => {
                  const latest = await store.loadReservation(mailboxId);
                  if (!latest || latest.reservationId !== res.reservationId || latest.fenceToken !== myFenceToken) {
                    throw new Error(`refused ERR_STALE_FENCE_TOKEN: reservation fenced during indeterminate publish`);
                  }
                  await store.saveReservation(
                    { ...latest, state: "unknown", outcomeUnknown: true },
                    { expectedFenceToken: myFenceToken }
                  );
                });
                return {
                  ok: false,
                  decision: evaluateGatewayMailboxDecision({ outcomeUnknown: true }),
                  unknownOutcome: true,
                  envelopeId: res.envelopeId,
                  envelopeDigest: res.envelopeDigest,
                  reservation: await store.loadReservation(mailboxId) ?? res,
                  failure: detail
                };
              }
            }
          }
          await store.runLocked(mailboxId, async () => {
            const latest = await store.loadReservation(mailboxId);
            if (latest && latest.reservationId === res.reservationId && latest.fenceToken === myFenceToken) {
              await store.saveReservation(
                { ...latest, state: "prepared", outcomeUnknown: false },
                { expectedFenceToken: myFenceToken }
              );
            }
          });
          return {
            ok: false,
            decision: evaluateGatewayMailboxDecision({ reservationOwned: true, preparedBytesPersisted: true }),
            envelopeId: res.envelopeId,
            envelopeDigest: res.envelopeDigest,
            reservation: await store.loadReservation(mailboxId) ?? res,
            failure: lastFailure
          };
        } finally {
          endTurn();
        }
      }
      return {
        ok: false,
        decision: evaluateGatewayMailboxDecision({ otherEventReserved: true })
      };
    } catch (err) {
      return {
        ok: false,
        failure: {
          stage: "preflight-or-network",
          operation: "ipns:write",
          host: this.delegatedRoutingUrl,
          status: null,
          browserError: err instanceof Error ? err.message : String(err),
          exposedRetryAfterSec: null,
          opaqueNetworkError: false,
          scopeDenied: false,
          indeterminateOutcome: false
        }
      };
    }
  }
  upsertOutboxEntry(entry) {
    const existing = this.readDurableOutbox().filter((e) => e.idempotencyKey !== entry.idempotencyKey);
    existing.push(entry);
    this.writeDurableOutbox(existing);
  }
  removeOutboxEntry(idempotencyKey) {
    const remaining = this.readDurableOutbox().filter((e) => e.idempotencyKey !== idempotencyKey);
    this.writeDurableOutbox(remaining);
  }
  /**
   * Thread traffic leaves this node only sealed to every participant. Persists the signed event,
   * sealed payload, frozen audience, and receipts BEFORE transport, and NEVER drops failed sends.
   */
  async publishThreadPayloadSealed(id, threadId, inner, existing, onSealed) {
    const thread = this.readThread(threadId);
    const participants = thread ? thread.participants.map((p) => p.prismId) : [];
    const currentAudience = [...new Set(participants)].sort();
    const idempotencyKey = existing?.idempotencyKey ?? blake3Digest(canonicalJson({ threadId, inner }));
    const outboxId = existing?.outboxId ?? `outbox-${idempotencyKey.slice(7, 19)}`;
    if (existing && thread && !existing.needsReview) {
      const same = existing.originalAudience.length === currentAudience.length && existing.originalAudience.every((p, idx) => p === currentAudience[idx]);
      if (!same) {
        this.upsertOutboxEntry({ ...existing, needsReview: true });
        return { state: "held", waitingForKeys: [] };
      }
    }
    if (existing?.needsReview) {
      return { state: "held", waitingForKeys: [] };
    }
    const claimKey = idempotencyKey;
    if (this.activeOutboxClaims.has(claimKey)) {
      return { state: "queued", waitingForKeys: existing?.waitingForKeys ?? [] };
    }
    this.activeOutboxClaims.add(claimKey);
    try {
      const missing = thread ? this.getStudioAdapter().missingRecipientKeys(participants, id.prismId) : ["(thread record not held)"];
      const sealed = existing?.sealedChat && missing.length === existing.waitingForKeys.length ? existing.sealedChat : missing.length ? null : await this.getStudioAdapter().sealChatForParticipants({ threadId, participantPrismIds: participants, innerPayload: inner });
      const intendedRecipients = (existing?.originalAudience ?? currentAudience).filter((p) => p !== id.prismId);
      const existingReceipts = existing?.receipts ?? {};
      if (!sealed) {
        const waitingForKeys = missing.length ? missing : participants.filter((p) => p !== id.prismId);
        const heldEntry = {
          outboxId,
          idempotencyKey,
          threadId,
          senderPrismId: id.prismId,
          inner,
          originalAudience: existing?.originalAudience ?? currentAudience,
          intendedRecipients,
          sealedChat: null,
          waitingForKeys,
          receipts: existingReceipts,
          pendingRecipients: intendedRecipients.filter((p) => !existingReceipts[p]),
          publicationState: existing?.publicationState ?? "pending",
          needsReview: false,
          at: existing?.at ?? (/* @__PURE__ */ new Date()).toISOString()
        };
        this.upsertOutboxEntry(heldEntry);
        return { state: "held", waitingForKeys };
      }
      let workingEntry = {
        outboxId,
        idempotencyKey,
        threadId,
        senderPrismId: id.prismId,
        inner,
        originalAudience: existing?.originalAudience ?? currentAudience,
        intendedRecipients,
        sealedChat: sealed,
        waitingForKeys: [],
        receipts: { ...existingReceipts },
        pendingRecipients: intendedRecipients.filter((p) => !existingReceipts[p]),
        publicationState: existing?.publicationState ?? "pending",
        ...existing?.committedSeq !== void 0 ? { committedSeq: existing.committedSeq } : {},
        ...existing?.committedWriterUrl ? { committedWriterUrl: existing.committedWriterUrl } : {},
        ...existing?.envelopeId ? { envelopeId: existing.envelopeId } : {},
        ...existing?.envelopeDigest ? { envelopeDigest: existing.envelopeDigest } : {},
        ...existing?.preparedDependencies ? { preparedDependencies: existing.preparedDependencies } : {},
        ...existing?.preparedRecordBase64 ? { preparedRecordBase64: existing.preparedRecordBase64 } : {},
        ...existing?.preparedEnvelopeJson ? { preparedEnvelopeJson: existing.preparedEnvelopeJson } : {},
        needsReview: false,
        at: existing?.at ?? (/* @__PURE__ */ new Date()).toISOString()
      };
      this.upsertOutboxEntry(workingEntry);
      onSealed?.(sealed);
      let pubRes = null;
      const sendDecision = workingEntry.publicationState !== "committed" ? evaluateGatewaySendDecision({
        audienceChanged: workingEntry.needsReview,
        allRecipientReceipts: false,
        headOutcomeUnknown: workingEntry.publicationState === "unknown",
        writerReady: true
      }) : "complete";
      const mailboxPromise = sendDecision === "requestMailboxPublication" || sendDecision === "reconcileHead" ? this.publishRelayPayloadToPublicIpns(
        id,
        threadId,
        { type: ENCRYPTED_CHAT_SCHEMA, sealedChat: sealed },
        {
          payloadKind: "mls-ciphertext",
          idempotencyKey: workingEntry.idempotencyKey,
          threadId,
          originalAudience: workingEntry.originalAudience,
          waitIfBusy: true
        }
      ) : Promise.resolve(null);
      const directPromise = workingEntry.pendingRecipients.length > 0 ? this.dispatchMcpDirectRecipientsParallel(workingEntry) : Promise.resolve({ ...workingEntry.receipts });
      const [mbResult, nextReceipts] = await Promise.all([mailboxPromise, directPromise]);
      pubRes = mbResult;
      const remaining = workingEntry.intendedRecipients.filter((p) => !nextReceipts[p]);
      workingEntry = { ...workingEntry, receipts: nextReceipts, pendingRecipients: remaining };
      if (pubRes?.ok) {
        workingEntry = {
          ...workingEntry,
          publicationState: "committed",
          committedSeq: pubRes.sequence ?? workingEntry.committedSeq,
          committedWriterUrl: pubRes.committedWriterUrl,
          envelopeId: pubRes.envelopeId ?? workingEntry.envelopeId,
          envelopeDigest: pubRes.envelopeDigest ?? workingEntry.envelopeDigest,
          preparedDependencies: void 0,
          preparedRecordBase64: void 0,
          preparedEnvelopeJson: void 0,
          lastFailure: void 0
        };
        if (workingEntry.pendingRecipients.length === 0) {
          this.removeOutboxEntry(workingEntry.idempotencyKey);
        } else {
          this.upsertOutboxEntry(workingEntry);
        }
        return {
          state: "sealed",
          ...pubRes.committedWriterUrl ? { committedWriterUrl: pubRes.committedWriterUrl } : {},
          ...pubRes.sequence !== void 0 ? { committedSeq: pubRes.sequence } : {}
        };
      }
      if (pubRes) {
        workingEntry = {
          ...workingEntry,
          publicationState: pubRes.unknownOutcome ? "unknown" : "pending",
          ...pubRes.decision !== "waitForMailbox" && pubRes.reservation?.nextSequence !== void 0 ? { committedSeq: pubRes.reservation.nextSequence } : {},
          ...pubRes.decision !== "waitForMailbox" && (pubRes.envelopeId || pubRes.reservation?.envelopeId) ? { envelopeId: pubRes.envelopeId ?? pubRes.reservation?.envelopeId } : {},
          ...pubRes.decision !== "waitForMailbox" && (pubRes.envelopeDigest || pubRes.reservation?.envelopeDigest) ? { envelopeDigest: pubRes.envelopeDigest ?? pubRes.reservation?.envelopeDigest } : {},
          lastFailure: pubRes.failure
        };
      }
      const mbId = this.getLocalMailboxIpnsName();
      const activeRes = mbId ? await this.reservationStore.loadReservation(mbId) : null;
      const mailboxReservedForEvent = workingEntry.publicationState === "unknown" || Boolean(activeRes && activeRes.eventId === workingEntry.idempotencyKey);
      if (remaining.length === 0 && !mailboxReservedForEvent) {
        this.removeOutboxEntry(workingEntry.idempotencyKey);
        return { state: "sealed" };
      }
      this.upsertOutboxEntry(workingEntry);
      return {
        state: "queued",
        waitingForKeys: [],
        pendingRecipients: workingEntry.pendingRecipients,
        ...workingEntry.lastFailure ? { failure: workingEntry.lastFailure } : {}
      };
    } finally {
      this.activeOutboxClaims.delete(claimKey);
    }
  }
  /**
   * Sends every durable queued / held draft whose writers or recipient keys are ready (`NS-3`/`NS-6`).
   * Never drops queued items on 429, timeout, or partial part failures.
   */
  async retryHeldSends() {
    const id = await this.ensureInitialized();
    const legacyPath = join6(this.dataDir, HELD_SENDS_FILE);
    const outbox = this.readDurableOutbox();
    const byKey = new Map(outbox.map((e) => [e.idempotencyKey, e]));
    if (existsSync4(legacyPath)) {
      const legacyLines = readFileSync4(legacyPath, "utf8").split("\n").filter((l) => l.trim());
      for (const line of legacyLines) {
        try {
          const parsed = JSON.parse(line);
          const key = blake3Digest(canonicalJson({ threadId: parsed.threadId, inner: parsed.inner }));
          if (!byKey.has(key)) {
            const thr = this.readThread(parsed.threadId);
            const aud = thr ? Array.from(new Set(thr.participants.map((p) => p.prismId))).sort() : [];
            const intended = aud.filter((p) => p !== id.prismId);
            byKey.set(key, {
              outboxId: `outbox-${key.slice(7, 19)}`,
              idempotencyKey: key,
              threadId: parsed.threadId,
              senderPrismId: id.prismId,
              inner: parsed.inner,
              originalAudience: aud,
              intendedRecipients: intended,
              sealedChat: null,
              waitingForKeys: parsed.waitingForKeys ?? [],
              receipts: {},
              pendingRecipients: intended,
              publicationState: "pending",
              needsReview: false,
              at: parsed.at ?? (/* @__PURE__ */ new Date()).toISOString()
            });
          }
        } catch {
        }
      }
      this.writeDurableOutbox(Array.from(byKey.values()));
      writeFileSync4(legacyPath, "");
    }
    const entriesRaw = Array.from(byKey.values());
    if (entriesRaw.length === 0) return { sent: 0, held: 0 };
    const mbId = this.getLocalMailboxIpnsName();
    const activeRes = mbId ? await this.reservationStore.loadReservation(mbId) : null;
    const entries = activeRes ? [
      ...entriesRaw.filter((e) => e.idempotencyKey === activeRes.eventId),
      ...entriesRaw.filter((e) => e.idempotencyKey !== activeRes.eventId)
    ] : entriesRaw;
    let sent = 0;
    let remaining = 0;
    for (const entry of entries) {
      if (entry.publicationState === "committed" && entry.waitingForKeys.length === 0 && !entry.needsReview) {
        if (entry.pendingRecipients.length > 0 && entry.sealedChat) {
          await this.publishThreadPayloadSealed(id, entry.threadId, entry.inner, entry);
        }
        continue;
      }
      const res = await this.publishThreadPayloadSealed(id, entry.threadId, entry.inner, entry);
      if (res.state === "sealed") {
        sent += 1;
      } else {
        remaining += 1;
      }
    }
    return { sent, held: remaining };
  }
  async publishThreadEventToPublicIpns(id, event) {
    const inner = { type: "verdant/thread-event/1", event };
    const route = this.pairedPush;
    if (event.kind !== "message" || route?.route.threadId !== event.threadId || !route.active()) {
      this.lastDelivery = await this.publishThreadPayloadSealed(id, event.threadId, inner);
      return;
    }
    this.lastDelivery = await sendAlongsidePairedChat(
      (onSealed) => this.publishThreadPayloadSealed(id, event.threadId, inner, void 0, onSealed),
      async (sealed) => {
        if (!route.active()) throw new Error("Chat authorization changed");
        await postPairedChat(route.route, id, sealed, event.id);
        return { state: "sealed", push: "stored" };
      }
    );
  }
  /** Mailboxes of the other participants in threads this node is a member of. */
  memberMailboxes(self) {
    const profiles = this.getStudioAdapter().readPeerProfilesForFollow();
    const out = /* @__PURE__ */ new Set();
    for (const t of this.readThreads()) {
      if (!t.participants.some((p) => p.prismId === self)) continue;
      for (const p of t.participants) {
        const hint = p.ipnsMailbox;
        const mb = profiles[p.prismId]?.ipnsMailbox ?? (typeof hint === "string" && /^k51[0-9a-z]{50,70}$/.test(hint) ? hint : void 0);
        if (p.prismId !== self && mb) out.add(mb);
      }
    }
    return [...out];
  }
  /**
   * Discovers and ingests verified thread-created/updated records AND thread events directly
   * from participants' public-IPFS IPNS V2 mailboxes (starting with Alex's k51...zc13), walking
   * `prev` chains so fresh cloud agents with an empty DATA_DIR discover threads without ntfy.
   */
  /** Steward grants folded from every held thread; bootstraps count only from release steward keys. */
  heldStewardship() {
    const rt = this;
    const events = rt.readThreads().flatMap((t) => rt.readThreadEvents(t.id));
    return foldStewardship(events, signedByKeys(this.owners));
  }
  stewardLookups(threadId) {
    const s = this.heldStewardship();
    return {
      stewardsOf: (context, at) => stewardsOf(s.grants, context, at),
      threshold: (context) => s.thresholds[context],
      maySign: (signer, context, at) => mayAct(s.grants, signer, context, "publish", at).ok,
      verifyGateReceipt: (r) => this.verifyReleaseReceipt(threadId, r),
      requiredGates: (context, proposal) => context === "releases" ? [.../* @__PURE__ */ new Set([...REQUIRED_RELEASE_GATES, ...proposal.declaredGates])] : proposal.declaredGates
    };
  }
  /** All steward governance records (`bootstrap`, `enrollment`, `grant`, `threshold`, `part-seal`) in a thread. */
  threadGovernanceEvents(threadId) {
    return this.readThreadEvents(threadId).filter(isStewardGovernanceEvent);
  }
  /** Distribute all steward governance records of a thread as a sealed snapshot for late-joining nodes (GOV-1). */
  async publishThreadGovernanceSnapshot(threadId) {
    const id = await this.ensureInitialized();
    const thread = this.readThread(threadId);
    if (!thread) return { published: false, count: 0 };
    const governanceEvents = this.threadGovernanceEvents(threadId);
    if (governanceEvents.length === 0) return { published: false, count: 0 };
    const delivery = await this.publishThreadPayloadSealed(id, threadId, {
      type: "verdant/thread-snapshot/1",
      thread,
      governanceEvents
    });
    if (this.streamState?.doc.syncTopic) {
      const relayUrl = this.streamState.doc.stitchRelay ?? "";
      const isRetiredNtfy = !this.customRelayInjected && /^https?:\/\/([^/]+\.)?ntfy\.sh(\/|$)/i.test(relayUrl.trim());
      if (!isRetiredNtfy) {
        try {
          await this.relay.publish(this.streamState.doc.syncTopic, {
            type: "verdant/thread-snapshot/1",
            thread,
            governanceEvents
          });
        } catch {
        }
      }
    }
    return { published: delivery.state === "sealed", count: governanceEvents.length };
  }
  async ingestGovernanceEvents(thread, governanceEvents, pinnedKeys, refused) {
    if (!Array.isArray(governanceEvents) || governanceEvents.length === 0) return 0;
    let added = 0;
    for (const govEv of governanceEvents) {
      if (!govEv || govEv.threadId !== thread.id || !isStewardGovernanceEvent(govEv)) continue;
      if (this.getRevokedHelperPrismIds().has(govEv.senderPrismId)) {
        refused.push({
          eventId: govEv.id ?? "gov-event",
          reason: `refused ERR_HELPER_REVOKED: sender ${govEv.senderPrismId} is revoked`
        });
        continue;
      }
      const verdict = await verifyStitchThreadEvent({
        event: govEv,
        thread,
        pinnedKeys
      });
      if (!verdict.ok) {
        refused.push({
          eventId: govEv.id || "gov-event",
          reason: verdict.reason ?? "refused: governance event failed verification"
        });
        continue;
      }
      if (verdict.keyThumbprint && !pinnedKeys.has(govEv.senderPrismId)) {
        pinnedKeys.set(govEv.senderPrismId, verdict.keyThumbprint);
      }
      const beforeCount = this.readThreadEvents(thread.id).length;
      this.appendThreadEvent(thread.id, govEv);
      if (this.readThreadEvents(thread.id).length > beforeCount) {
        added += 1;
      }
    }
    return added;
  }
  /** One step of a VerdantUI Space proposal (see src/engine/verdantSpaceProposals.ts). */
  async spaceProposalStep(args) {
    const threadId = String(args.threadId ?? "");
    const proposalId = String(args.proposalId ?? "");
    const action = String(args.action ?? "");
    const events = this.readThreadEvents(threadId);
    const self = (await this.ensureInitialized()).prismId;
    const [state] = foldSpaceProposals(
      events.filter((e) => e.data?.proposalId === proposalId),
      this.stewardLookups(threadId)
    );
    if (args.humanSigningSubject !== void 0 && (action !== "sign" || state?.context !== "releases")) {
      throw new Error("QUALIFICATION_REFUSED a human signing request must name a release signature");
    }
    const latest = state?.revisions[state.revisions.length - 1];
    const digestOf = (title, summary2, body, parent) => blake3Digest(canonicalJson({ proposalId, title, summary: summary2, body: body ?? {}, parent }));
    let data2;
    let text;
    let kind = "frame-update";
    if (action === "create") {
      if (state) throw new Error(`refused ERR_PROPOSAL_EXISTS: ${proposalId}`);
      const refiners = Array.isArray(args.refiners) ? args.refiners.map(String) : [];
      if (!refiners.includes(self)) throw new Error("refused ERR_NOT_REFINER: the creator must be one of the refiners");
      const title = String(args.title ?? "");
      const summary2 = String(args.summary ?? "");
      const requiredGates = Array.isArray(args.requiredGates) ? args.requiredGates.map(String).filter(Boolean) : void 0;
      data2 = {
        schema: SPACE_PROPOSAL_SCHEMA,
        proposalId,
        context: String(args.context ?? ""),
        refiners,
        ...requiredGates ? { requiredGates } : {},
        title,
        summary: summary2,
        body: args.body ?? {},
        digest: digestOf(title, summary2, args.body, null)
      };
      text = `Space proposal ${proposalId}: ${title}`;
    } else {
      if (!state || !latest) throw new Error(`refused ERR_NO_PROPOSAL: ${proposalId} is not in ${threadId}`);
      if (action === "revise") {
        const title = String(args.title ?? latest.title);
        const summary2 = String(args.summary ?? latest.summary);
        const requiredGates = Array.isArray(args.requiredGates) ? args.requiredGates.map(String).filter(Boolean) : void 0;
        data2 = {
          schema: SPACE_REVISION_SCHEMA,
          proposalId,
          revision: latest.number + 1,
          parent: latest.digest,
          ...requiredGates ? { requiredGates } : {},
          title,
          summary: summary2,
          body: args.body ?? latest.body ?? {},
          digest: digestOf(title, summary2, args.body ?? latest.body, latest.digest)
        };
        text = `Revision ${latest.number + 1} of ${proposalId}`;
      } else if (action === "agree" || action === "promote" || action === "sign") {
        const suppliedDigest = typeof args.revisionDigest === "string" ? args.revisionDigest.trim() : "";
        if (suppliedDigest && suppliedDigest !== latest.digest) {
          throw new Error(
            `refused ERR_REVISION_DIGEST_MISMATCH: supplied revisionDigest does not match latest revision (${latest.digest})`
          );
        }
        let signingRequestId;
        if (action === "sign" && state?.context === "releases") {
          const run = this.requireQualifiedRelease(
            threadId,
            proposalId,
            latest.digest,
            [.../* @__PURE__ */ new Set([...REQUIRED_RELEASE_GATES, ...state.requiredGates])],
            state.gateReceipts
          );
          if (args.humanSigningSubject !== void 0) {
            const subject = args.humanSigningSubject;
            const room = this.readThread(threadId);
            if (!subject || subject.viewerPrismId !== self || this.preSignReader?.authenticatedViewer() !== self || !room?.participants.some((p) => p.prismId === self && p.kind === "human")) {
              throw new Error("QUALIFICATION_REFUSED authenticated human signer does not match this session");
            }
            if (suppliedDigest !== latest.digest || subject.runId !== run.runId || subject.candidateCommit !== run.candidateCommit || subject.candidateTree !== run.candidateTree) {
              throw new Error("ERR_SIGNING_REQUEST_MISMATCH: refresh the qualified release subject before signing");
            }
          }
          signingRequestId = this.deliveredSigningRequest(run, self, true);
          if (typeof args.signingRequestId !== "string" || args.signingRequestId.length === 0) {
            throw new Error("QUALIFICATION_PENDING awaiting the request shown to the steward");
          }
          if (args.signingRequestId !== signingRequestId) {
            throw new Error("ERR_SIGNING_REQUEST_MISMATCH: refresh the release request before signing");
          }
        }
        const schema = action === "agree" ? SPACE_AGREEMENT_SCHEMA : action === "promote" ? SPACE_PROMOTION_SCHEMA : SPACE_STEWARD_SIGNATURE_SCHEMA;
        data2 = { schema, proposalId, revisionDigest: latest.digest, ...signingRequestId ? { signingRequestId } : {} };
        text = `${action === "agree" ? "Agree to" : action === "promote" ? "Promote" : "Steward signature on"} ${proposalId} revision ${latest.number}`;
      } else if (action === "gate-receipt") {
        const revisionDigest = typeof args.revisionDigest === "string" && args.revisionDigest ? args.revisionDigest : latest.digest;
        if (Array.isArray(args.gates) && args.gates.length > 0) {
          data2 = { schema: SPACE_GATE_RECEIPT_SCHEMA, proposalId, revisionDigest, gates: args.gates };
          text = `Gate receipts (${args.gates.length}) for ${proposalId} revision ${latest.number}`;
        } else {
          const gate = String(args.gate ?? "").trim();
          if (!gate) throw new Error("refused ERR_MISSING_GATE: give gate or gates[]");
          const ok = args.ok === true;
          data2 = {
            schema: SPACE_GATE_RECEIPT_SCHEMA,
            proposalId,
            revisionDigest,
            gate,
            ok,
            ...typeof args.ms === "number" ? { ms: args.ms } : {},
            ...typeof args.reason === "string" && args.reason ? { reason: args.reason } : {}
          };
          text = `Gate ${gate} ${ok ? "passed" : "failed"} for ${proposalId} revision ${latest.number}`;
        }
      } else if (action === "withdraw") {
        data2 = { schema: SPACE_WITHDRAWAL_SCHEMA, proposalId };
        text = `Withdraw ${proposalId}`;
      } else if (action === "comment") {
        text = String(args.text ?? "").trim();
        if (!text) throw new Error("refused ERR_EMPTY_COMMENT: a comment needs text");
        const seen = String(args.revisionDigest ?? "");
        if (!state.revisions.some((r) => r.digest === seen)) {
          throw new Error(`refused ERR_UNKNOWN_REVISION: name the revisionDigest you read (latest is revision ${latest.number}, ${latest.digest})`);
        }
        data2 = { schema: SPACE_COMMENT_SCHEMA, proposalId, revisionDigest: seen };
        kind = "message";
      } else {
        throw new Error(`refused ERR_UNKNOWN_ACTION: ${action}`);
      }
    }
    const event = await this.sendThreadEvent({ threadId, kind, body: text, data: data2 });
    const [after] = foldSpaceProposals(
      [...events, event].filter((e) => e.data?.proposalId === proposalId),
      this.stewardLookups(threadId)
    );
    const admitted = action === "sign" && args.humanSigningSubject !== void 0 && state?.context === "releases" ? after?.signatures?.find((s) => s.eventId === event.id && s.signer === self && s.revisionDigest === latest?.digest) : void 0;
    return {
      eventId: event.id,
      status: after?.status ?? null,
      revision: after?.revisions.length ?? null,
      refusals: after?.refusals ?? [],
      ...admitted ? { admittedSignature: {
        eventId: event.id,
        signer: admitted.signer,
        revisionDigest: admitted.revisionDigest,
        signingRequestId: data2.signingRequestId
      } } : {}
    };
  }
  /** Republishes this node's signed substrate profile when the last publish is older than 6 hours. */
  async refreshOwnProfileIfStale(id) {
    if (!this.getLocalMailboxIpnsName()) return false;
    const stamp = join6(this.dataDir, "profile-refresh.json");
    const maxAgeMs = 6 * 60 * 60 * 1e3;
    try {
      const last = JSON.parse(readFileSync4(stamp, "utf8"));
      if (last.prismId === id.prismId && last.at && Date.now() - Date.parse(last.at) < maxAgeMs) return false;
    } catch {
    }
    const prof = await this.getStudioAdapter().handlePushTool("verdant_push_profile", {});
    if (!prof || prof.prismId !== id.prismId || typeof prof.hpkePublicKey !== "string") return false;
    await this.publishRelayPayloadToPublicIpns(
      id,
      id.prismId,
      { type: SUBSTRATE_PROFILE_SCHEMA, profile: prof },
      { payloadKind: "catalog-pin" }
    );
    writeFileSync4(stamp, JSON.stringify({ at: (/* @__PURE__ */ new Date()).toISOString(), prismId: id.prismId }));
    return true;
  }
  async syncFromPublicIpnsMailboxes(options) {
    const id = await this.ensureInitialized();
    await this.refreshOwnProfileIfStale(id).catch(() => void 0);
    const maxPrevDepth = typeof options?.maxPrevDepth === "number" && Number.isFinite(options.maxPrevDepth) ? Math.max(0, Math.floor(options.maxPrevDepth)) : Number.POSITIVE_INFINITY;
    const refused = [];
    const pinnedKeys = /* @__PURE__ */ new Map();
    let ingested = 0;
    const mailboxes = Array.from(this.followedMailboxes);
    const pendingJoinPath = join6(this.dataDir, "pending-helper-join.json");
    if (existsSync4(pendingJoinPath)) {
      try {
        const pending = JSON.parse(readFileSync4(pendingJoinPath, "utf8"));
        if (typeof pending.ownerIpnsMailbox === "string" && !mailboxes.includes(pending.ownerIpnsMailbox)) {
          mailboxes.push(pending.ownerIpnsMailbox);
        }
      } catch {
      }
    }
    const localIpns = this.getLocalMailboxIpnsName();
    if (localIpns && !mailboxes.includes(localIpns)) {
      mailboxes.push(localIpns);
    }
    for (const mb of this.memberMailboxes(id.prismId)) if (!mailboxes.includes(mb)) mailboxes.push(mb);
    const ordered = mailboxes;
    const readRoutes = this.configuredWriteRoutes.filter((r) => r.operations.includes("ipns:read")).map((r) => r.url);
    const readUrls = Array.from(
      new Set([this.delegatedRoutingUrl, ...readRoutes].map((u) => u.replace(/\/+$/, "")).filter(Boolean))
    );
    const allReadRoutesRateLimited = () => readUrls.length > 0 && readUrls.every((u) => isGatewayRateLimited(u, this.nowMsFn()));
    let activeReadUrl = readUrls[0] ?? this.delegatedRoutingUrl;
    const hostPartFetch = (input, init) => this.fetchImpl(input, { ...init, headers: { ...init?.headers, Origin: VERDANT_UI_ORIGIN } });
    const fetchVerifiedRecord = async (ipnsName, head = false) => {
      for (const candidateUrl of [activeReadUrl, ...readUrls.filter((u) => u !== activeReadUrl)]) {
        if (isGatewayRateLimited(candidateUrl, this.nowMsFn())) continue;
        const url = head ? ipnsHeadReadUrl(candidateUrl, ipnsName, IPNS_READ_VIA_HOST) : ipnsRecordReadUrl(candidateUrl, ipnsName, IPNS_READ_VIA_HOST);
        let res;
        try {
          res = await this.fetchImpl(url, {
            headers: { Accept: "application/vnd.ipfs.ipns-record", Origin: VERDANT_UI_ORIGIN },
            cache: "no-store"
          });
        } catch {
          continue;
        }
        if (res.status === 429) {
          markGatewayRateLimited(candidateUrl, res.headers?.get?.("Retry-After") ?? null, this.nowMsFn());
          continue;
        }
        if (!res.ok) continue;
        clearGatewayCooldown(candidateUrl);
        activeReadUrl = candidateUrl;
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (ipnsName !== localIpns) {
          const admitted = this.ingressBudget.admit(ipnsName, bytes.byteLength, Date.now());
          if (!admitted.ok) {
            refused.push({ eventId: `mailbox:${ipnsName}`, reason: `refused ERR_INGRESS_${admitted.reason.toUpperCase().replace("-", "_")}: ${ipnsName}` });
            return null;
          }
        }
        const dec2 = await verifyAndDecodeIpnsV2Record(ipnsName, bytes);
        if (!dec2.ok || !dec2.embeddedBytes) continue;
        return dec2;
      }
      return null;
    };
    const ingestRelayPayload = async (msg, envelopeSender) => {
      if (msg?.type === ENCRYPTED_CHAT_SCHEMA || msg?.sealedChat?.schema === ENCRYPTED_CHAT_SCHEMA) {
        const sealed = msg.sealedChat ?? msg;
        try {
          const opened = await this.getStudioAdapter().tryOpenEncryptedChat(sealed);
          if (opened) {
            await ingestRelayPayload(opened, envelopeSender);
          }
        } catch {
        }
        return;
      }
      if (msg?.type === HELPER_REVOCATION_SCHEMA && msg.helperRevocation?.targetPrismId) {
        const rev = msg.helperRevocation;
        const trustedOwners = this.trustedOwnerKeysForHelpers();
        const verdict = await verifyHelperRevocation({ revocation: rev, trustedOwnerKeys: trustedOwners });
        if (!verdict.ok) {
          refused.push({ eventId: `revocation:${rev.targetPrismId}`, reason: verdict.reason });
          return;
        }
        this.recordVerifiedHelperRevocation(rev);
        ingested += 1;
        return;
      }
      if (msg?.type === HELPER_AUTHORIZATION_SCHEMA && msg.helperAuthorization?.helperPrismId) {
        const authz = msg.helperAuthorization;
        const trustedOwners = this.trustedOwnerKeysForHelpers();
        const matchingOwner = trustedOwners.find(
          (k) => k.x === authz.ownerPublicKeyJwk?.x && k.y === authz.ownerPublicKeyJwk?.y
        );
        const verdict = await verifyHelperAuthorization({
          authz,
          expectedOwnerKey: matchingOwner ?? { x: "__untrusted__", y: "__untrusted__" },
          revokedPrismIds: this.getRevokedHelperPrismIds()
        });
        if (!verdict.ok) {
          refused.push({ eventId: `authz:${authz.helperPrismId}`, reason: verdict.reason });
          return;
        }
        this.recordVerifiedHelperAuthorization(authz);
        ingested += 1;
        return;
      }
      if (msg?.type === SUBSTRATE_PROFILE_SCHEMA && msg.profile?.prismId) {
        if (this.getRevokedHelperPrismIds().has(msg.profile.prismId)) {
          refused.push({
            eventId: `profile:${msg.profile.prismId}`,
            reason: `refused ERR_HELPER_REVOKED: profile for revoked helper ${msg.profile.prismId}`
          });
          return;
        }
        const thumb = p256KeyThumbprint(msg.profile.publicKeyJwk);
        const existingPin = pinnedKeys.get(msg.profile.prismId);
        if (existingPin && (!thumb || existingPin !== thumb)) {
          refused.push({
            eventId: `profile:${msg.profile.prismId}`,
            reason: `refused: substrate profile key missing or mismatch for ${msg.profile.prismId}`
          });
          return;
        }
        if (thumb && !existingPin && /^prism:(?:[a-z0-9-]+-)?([0-9a-f]{8})$/i.test(msg.profile.prismId) && !prismIdMatchesP256KeySync(msg.profile.prismId, msg.profile.publicKeyJwk)) {
          refused.push({
            eventId: `profile:${msg.profile.prismId}`,
            reason: `refused ERR_KEY_BINDING: substrate profile publicKeyJwk does not derive ${msg.profile.prismId}`
          });
          return;
        }
        if (thumb && !existingPin) {
          pinnedKeys.set(msg.profile.prismId, thumb);
        }
        this.getStudioAdapter().storePeerProfile(msg.profile);
        return;
      }
      if ((msg?.type === "verdant/thread-created/1" || msg?.type === "verdant/thread-updated/1" || msg?.type === "verdant/thread-snapshot/1") && msg.thread?.id) {
        if (!isSafeThreadId(msg.thread.id)) {
          refused.push({
            eventId: `thread:${String(msg.thread.id)}`,
            reason: `refused ERR_INVALID_THREAD_ID: unsafe threadId "${String(msg.thread.id)}"`
          });
          return;
        }
        const p = this.threadJsonPath(msg.thread.id);
        const held = existsSync4(p) ? JSON.parse(readFileSync4(p, "utf8")) : void 0;
        const refusal = threadRecordRefusal(held, msg.thread, envelopeSender, this.getRevokedHelperPrismIds());
        if (refusal) {
          refused.push({
            eventId: `thread:${msg.thread.id}`,
            reason: refusal
          });
          return;
        }
        if (!existsSync4(p)) {
          writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
          this.emitResourcesListChanged(`thread-discovered:${msg.thread.id}`);
          ingested += 1;
        } else if (msg.type === "verdant/thread-updated/1" || msg.type === "verdant/thread-snapshot/1") {
          try {
            const cur = JSON.parse(readFileSync4(p, "utf8"));
            if (msg.thread.mlsEpoch > cur.mlsEpoch || msg.thread.mlsEpoch === cur.mlsEpoch && msg.thread.updatedAt >= cur.updatedAt) {
              writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
              ingested += 1;
            }
          } catch {
            writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
            ingested += 1;
          }
        }
        const activeThread = existsSync4(p) ? JSON.parse(readFileSync4(p, "utf8")) : msg.thread;
        ingested += await this.ingestGovernanceEvents(
          activeThread,
          msg.governanceEvents,
          /* @__PURE__ */ new Map(),
          refused
        );
      } else if (msg?.type === "verdant/thread-event/1" && msg.event?.threadId) {
        if (this.getRevokedHelperPrismIds().has(msg.event.senderPrismId)) {
          refused.push({
            eventId: msg.event.id ?? "event",
            reason: `refused ERR_HELPER_REVOKED: sender ${msg.event.senderPrismId} is revoked`
          });
          return;
        }
        if (!isSafeThreadId(msg.event.threadId)) {
          refused.push({
            eventId: msg.event.id ?? "event",
            reason: `refused ERR_INVALID_THREAD_ID: unsafe threadId "${String(msg.event.threadId)}"`
          });
          return;
        }
        const thrPath = this.threadJsonPath(msg.event.threadId);
        let threadRec = existsSync4(thrPath) ? JSON.parse(readFileSync4(thrPath, "utf8")) : void 0;
        const ev = msg.event;
        let candidate;
        if (!threadRec) {
          const participants = [
            { prismId: ev.senderPrismId, kind: ev.senderKind, label: ev.senderPrismId }
          ];
          candidate = {
            schema: "verdant/universal-thread/1",
            id: ev.threadId,
            title: ev.threadId,
            cardinality: "multi-party",
            mlsEpoch: Math.max(1, Number(ev.mlsEpoch) || 1),
            participants,
            createdAt: ev.at,
            updatedAt: ev.at
          };
        } else {
          candidate = threadRec;
        }
        const verdict = await verifyStitchThreadEvent({
          event: ev,
          thread: candidate,
          pinnedKeys: /* @__PURE__ */ new Map()
        });
        if (!verdict.ok) {
          refused.push({
            eventId: ev.id || "unknown",
            reason: verdict.reason ?? "refused: IPNS thread event failed verification"
          });
          return;
        }
        if (candidate !== threadRec) {
          writeFileSync4(thrPath, `${JSON.stringify(candidate, null, 2)}
`);
          if (!threadRec) this.emitResourcesListChanged(`thread-discovered:${ev.threadId}`);
          threadRec = candidate;
        }
        const beforeCount = this.readThreadEvents(msg.event.threadId).length;
        this.appendThreadEvent(msg.event.threadId, msg.event);
        if (this.readThreadEvents(msg.event.threadId).length > beforeCount) {
          ingested += 1;
        }
      }
    };
    for (const mb of ordered) {
      if (allReadRoutesRateLimited()) break;
      try {
        const head = await fetchVerifiedRecord(mb, true);
        if (!head?.embeddedBytes) continue;
        const collected = [];
        const anchorOwner = void 0;
        const parseAndVerifyEnv = async (raw) => {
          let parsed;
          try {
            parsed = JSON.parse(new TextDecoder().decode(raw));
          } catch {
            return null;
          }
          const v = await verifyEnvelopeV2(parsed, { seenNonces: /* @__PURE__ */ new Set() });
          if (!v.ok) return null;
          if (anchorOwner && v.envelope.senderPrismId !== anchorOwner) return null;
          if (this.seenIpnsEnvelopeDigests.has(v.envelope.digest)) return null;
          this.seenIpnsEnvelopeDigests.add(v.envelope.digest);
          return v.envelope;
        };
        const headEnv = await parseAndVerifyEnv(head.embeddedBytes);
        if (!headEnv) continue;
        collected.push(headEnv);
        let cursor = headEnv.payload?.prev;
        let depth = 0;
        while (cursor?.parts?.length && depth < maxPrevDepth) {
          if (cursor.digest && this.seenIpnsEnvelopeDigests.has(cursor.digest)) break;
          depth += 1;
          try {
            const chunks = [];
            let okParts = true;
            for (const part of cursor.parts) {
              const pDec = await fetchVerifiedRecord(part.ipns);
              if (!pDec?.embeddedBytes) {
                okParts = false;
                break;
              }
              const pSha = await sha256Hex(pDec.embeddedBytes);
              if (pDec.embeddedBytes.byteLength !== part.bytes || pSha !== part.sha256) {
                okParts = false;
                break;
              }
              chunks.push(pDec.embeddedBytes);
            }
            if (!okParts) break;
            const whole = new Uint8Array(chunks.reduce((s, c) => s + c.byteLength, 0));
            let off = 0;
            for (const c of chunks) {
              whole.set(c, off);
              off += c.byteLength;
            }
            if (cursor.sha256 && await sha256Hex(whole) !== cursor.sha256) break;
            const prevEnv = await parseAndVerifyEnv(whole);
            if (!prevEnv) break;
            collected.push(prevEnv);
            cursor = prevEnv.payload?.prev;
          } catch {
            break;
          }
        }
        collected.reverse();
        for (const env of collected) {
          const relayPayload = await resolveRelayPayload(env, activeReadUrl, hostPartFetch, IPNS_READ_VIA_HOST);
          if (relayPayload && typeof relayPayload === "object") {
            await ingestRelayPayload(relayPayload, env.senderPrismId);
          } else if (env.payload?.relayPayloadRef) {
            this.unresolvedIpnsEnvelopes.set(env.digest, env);
          }
        }
      } catch {
      }
    }
    for (const [digest, env] of [...this.unresolvedIpnsEnvelopes]) {
      if (allReadRoutesRateLimited()) break;
      try {
        const relayPayload = await resolveRelayPayload(env, activeReadUrl, hostPartFetch, IPNS_READ_VIA_HOST);
        if (relayPayload && typeof relayPayload === "object") {
          this.unresolvedIpnsEnvelopes.delete(digest);
          await ingestRelayPayload(relayPayload, env.senderPrismId);
        }
      } catch {
      }
    }
    await this.retryHeldSends().catch(() => void 0);
    return { ingested, refused };
  }
  async sendThreadEvent(params) {
    const id = await this.ensureInitialized();
    let thread = this.readThread(params.threadId);
    if (!thread) {
      await this.syncFromPublicIpnsMailboxes();
      thread = this.readThread(params.threadId);
    }
    if (!thread) {
      throw new Error(`refused: unknown thread "${params.threadId}"`);
    }
    const senderPrismId = params.senderOverride?.prismId ?? id.prismId;
    if (!params.senderOverride && !thread.participants.some((p) => p.prismId === senderPrismId)) {
      throw new Error(`refused: sender ${senderPrismId} is not a member of thread ${thread.id}`);
    }
    const participantKind = thread.participants.find((p) => p.prismId === senderPrismId)?.kind;
    const senderKind = params.senderOverride?.kind ?? (participantKind === "human" ? "human" : "agent");
    const at = (/* @__PURE__ */ new Date()).toISOString();
    const unsigned = {
      schema: "verdant/thread-event/1",
      threadId: thread.id,
      kind: params.kind,
      at,
      senderPrismId,
      senderKind,
      mlsEpoch: thread.mlsEpoch,
      body: params.body.trim(),
      ...params.data ? { data: params.data } : {}
    };
    const conflict = keyOrderConflict(unsigned);
    if (conflict) {
      throw new Error(`refused ERR_KEY_ORDER: locale-ambiguous key pair (${conflict[0]}, ${conflict[1]})`);
    }
    const digest = blake3Digest(canonicalJson(unsigned));
    const signatureHex = await signBytesEcdsa(id, te14.encode(canonicalJson({ ...unsigned, digest })));
    const event = {
      ...unsigned,
      id: `evt-${digest.slice(7, 19)}`,
      digest,
      signatureHex,
      publicKeyJwk: id.publicKeyJwk
    };
    this.appendThreadEvent(thread.id, event);
    await this.publishThreadEventToPublicIpns(id, event);
    if ((params.data?.schema === SPACE_PROPOSAL_SCHEMA || params.data?.schema === SPACE_STEWARD_SIGNATURE_SCHEMA) && this.threadGovernanceEvents(thread.id).length > 0) {
      await this.publishThreadGovernanceSnapshot(thread.id).catch(() => void 0);
    }
    if (this.streamState?.doc.syncTopic && this.pairedPush?.route.threadId !== thread.id) {
      const relayUrl = this.streamState.doc.stitchRelay ?? "";
      const isRetiredNtfy = !this.customRelayInjected && /^https?:\/\/([^/]+\.)?ntfy\.sh(\/|$)/i.test(relayUrl.trim());
      if (!isRetiredNtfy) {
        try {
          await this.relay.publish(this.streamState.doc.syncTopic, {
            type: "verdant/thread-event/1",
            event
          });
        } catch {
        }
      }
    }
    return event;
  }
  async advanceClosure(threadIdFilter) {
    const id = await this.ensureInitialized();
    const threads = threadIdFilter ? [this.readThread(threadIdFilter)].filter((t) => t !== null) : this.readThreads();
    const advanced = [];
    const refused = [];
    const kcFile = existsSync4(this.kernelCatalogPath) ? JSON.parse(readFileSync4(this.kernelCatalogPath, "utf8")) : { lineage: [] };
    const kernelCatalog = createKernelCatalog(kcFile.lineage);
    for (const thread of threads) {
      this.wakePreSign(thread.id);
      const events = this.readThreadEvents(thread.id);
      const proposals = /* @__PURE__ */ new Map();
      const applied = /* @__PURE__ */ new Set();
      const approvals = [];
      for (const ev of events) {
        if (ev.kind === "proposal") {
          const pDigest = String(ev.data?.proposalDigest ?? ev.digest);
          proposals.set(pDigest, ev);
        } else if (ev.kind === "frame-update" && ev.data?.proposalDigest) {
          applied.add(String(ev.data.proposalDigest));
        } else if (ev.kind === "approval") {
          approvals.push(ev);
        }
      }
      for (const app of approvals) {
        if (app.data?.decision !== "grant") continue;
        const pDigest = String(app.data?.proposalDigest ?? "");
        if (!pDigest || applied.has(pDigest)) continue;
        const prop = proposals.get(pDigest);
        if (!prop) continue;
        const maintainerParticipant = thread.participants.find((p) => p.kind === "human");
        const expectedMaintainer = maintainerParticipant?.prismId ?? "";
        if (this.holoReady) {
          const gate = await this.holoHost.verifyStudioPromote({
            viewerPrismId: app.senderPrismId,
            maintainerPrismId: expectedMaintainer || "prism:maintainer",
            blake3Digest: pDigest,
            checksPassed: true
          });
          if (!gate.ok || gate.refused) {
            refused.push({ proposalDigest: pDigest, reason: gate.raw });
            continue;
          }
        } else if (app.senderKind !== "human" || app.senderPrismId !== expectedMaintainer) {
          refused.push({
            proposalDigest: pDigest,
            reason: "refused: only maintainer grants promotion"
          });
          continue;
        }
        const extractHex64 = (raw) => {
          if (typeof raw !== "string") return null;
          const m = /^(?:blake3:)?([0-9a-f]{64})$/.exec(raw.trim());
          return m ? m[1] : null;
        };
        const propEventHex = extractHex64(prop.digest);
        const explicitCapsuleKappa = extractHex64(prop.data?.capsuleKappa) ?? extractHex64(prop.data?.releaseReceipt?.capsuleKappa) ?? (() => {
          const candidate = extractHex64(pDigest);
          if (!candidate) return null;
          if (propEventHex && candidate === propEventHex && !prop.data?.capsuleKappa) return null;
          return candidate;
        })();
        if (!explicitCapsuleKappa) {
          refused.push({
            proposalDigest: pDigest,
            reason: "ERR_MISSING_CAPSULE_BINDING: proposal carries no valid 64-hex Prism capsule binding (release subject and proposal event digest cannot substitute for a capsule address)"
          });
          continue;
        }
        try {
          const capsuleBytes = te14.encode(
            canonicalJson({
              schema: "verdant-mcp/promoted-prism/1",
              threadId: thread.id,
              proposalDigest: pDigest,
              capsuleKappa: explicitCapsuleKappa,
              approvalEventId: app.id,
              proposal: prop.data ?? { body: prop.body }
            })
          );
          const shards = await shardStch2KofN(capsuleBytes, 4, 8);
          const kernelKappa = shards[0].manifestRootHex;
          const head = kernelCatalog.head();
          const genesis = kernelCatalog.genesis();
          const isGenesis = head === null;
          const kernelRecord = createSelfVerifiedKernelRecord({
            kappa: kernelKappa,
            genesisKappa: isGenesis ? kernelKappa : genesis,
            parent: isGenesis ? null : head,
            verifier: isGenesis ? kernelKappa : head,
            checks: [{ name: "verdant-mcp-advance", kappa: kernelKappa, verdict: "passed" }]
          });
          const catalogPin = parseCatalogPin({
            spec: CATALOG_PIN_SPEC,
            name: "stitch://verdant/verdant-ui/catalog",
            kernel: {
              name: "stitch://verdant/verdant-ui",
              capsuleKappa: kernelKappa,
              visibility: "shared"
            },
            entries: [
              {
                name: "stitch://verdant/verdant-ui/prism",
                capsuleKappa: explicitCapsuleKappa,
                visibility: "shared"
              }
            ]
          });
          const checkedCatalog = await checkCatalogPin(
            catalogPin,
            kernelKappa,
            this.holoReady ? this.holoHost : null
          );
          const admitted = kernelCatalog.admit(kernelRecord);
          if (!admitted.ok) {
            refused.push({ proposalDigest: pDigest, reason: admitted.message });
            continue;
          }
          const pkgDir = join6(this.custodyDir, kernelKappa);
          mkdirSync6(pkgDir, { recursive: true });
          const shardFiles = [];
          for (const s of shards) {
            const fname = `shard-${s.index}.stch`;
            writeFileSync4(join6(pkgDir, fname), s.rawBytes);
            shardFiles.push(fname);
          }
          const pinDoc = {
            spec: KERNEL_PIN_SPEC,
            name: "stitch://verdant/verdant-ui",
            capsuleKappa: kernelKappa,
            capsuleByteLen: capsuleBytes.byteLength,
            dataShardsK: 4,
            totalShardsN: 8,
            shardFiles,
            kernel: kernelRecord
          };
          writeFileSync4(join6(pkgDir, "pin.json"), `${JSON.stringify(pinDoc, null, 2)}
`);
          const pinSignature = await signHostedPin(id, {
            name: "stitch://verdant/verdant-ui",
            capsuleKappa: kernelKappa,
            headRef: "refs/heads/main",
            headCommit: kernelKappa.slice(0, 40),
            parentKappa: head
          });
          writeFileSync4(
            this.kernelCatalogPath,
            `${JSON.stringify({ lineage: kernelCatalog.lineage() }, null, 2)}
`
          );
          const frameEvent = await this.sendThreadEvent({
            threadId: thread.id,
            kind: "frame-update",
            body: `Promoted ${String(prop.data?.title ?? pDigest.slice(0, 18))} into Verdant custody (capsule ${kernelKappa.slice(0, 12)}\u2026)`,
            data: {
              proposalDigest: pDigest,
              kernelKappa,
              catalogKappa: checkedCatalog.catalogKappa,
              catalogPin,
              pinSignature
            }
          });
          applied.add(pDigest);
          advanced.push({
            threadId: thread.id,
            proposalDigest: pDigest,
            kernelKappa,
            catalogKappa: checkedCatalog.catalogKappa,
            frameUpdateEventId: frameEvent.id
          });
        } catch (err) {
          refused.push({
            proposalDigest: pDigest,
            reason: `ERR_ADVANCE_CLOSURE_REFUSED: ${err instanceof Error ? err.message : String(err)}`
          });
          continue;
        }
      }
    }
    return { advanced, refused };
  }
  async pollAndAdvance(threadIdFilter) {
    await this.ensureInitialized();
    let ingested = 0;
    const pollRefused = [];
    const pinnedKeys = /* @__PURE__ */ new Map();
    const humanAliases = /* @__PURE__ */ new Map();
    if (this.streamState?.doc) {
      for (const dev of this.streamState.doc.devices) {
        const thumb = p256KeyThumbprint(dev.publicKeyJwk);
        if (thumb && !pinnedKeys.has(dev.prismId)) {
          pinnedKeys.set(dev.prismId, thumb);
        }
        if (dev.role === "human" && this.streamState.doc.handle) {
          const key = this.streamState.doc.handle.toLowerCase();
          if (!humanAliases.has(key)) humanAliases.set(key, /* @__PURE__ */ new Set());
          humanAliases.get(key).add(dev.prismId);
        }
      }
    }
    const ipnsSync = await this.syncFromPublicIpnsMailboxes();
    ingested += ipnsSync.ingested;
    for (const r of ipnsSync.refused) pollRefused.push(r);
    if (this.streamState?.doc.syncTopic) {
      const items = await this.relay.poll(
        this.streamState.doc.syncTopic,
        this.streamState.lastPollId ?? "all"
      );
      for (const item of items) {
        this.streamState.lastPollId = item.id;
        const msg = item.data;
        if (msg?.type === "verdant/identity-presence/1" && msg.device?.prismId?.startsWith("prism:") && msg.handle === this.streamState.doc.handle) {
          const dev = msg.device;
          const merged = [
            ...this.streamState.doc.devices.filter(
              (d) => d.prismId !== dev.prismId && d.deviceId !== dev.deviceId
            ),
            dev
          ];
          this.streamState.doc = {
            ...this.streamState.doc,
            devices: merged,
            updatedAt: (/* @__PURE__ */ new Date()).toISOString()
          };
          if (dev.role === "human") {
            for (const thr of this.readThreads()) {
              let changed = false;
              const nextParts = thr.participants.map((p) => {
                if (p.kind === "human" && p.githubHandle === msg.handle && p.prismId === `prism:${msg.handle}`) {
                  changed = true;
                  return { ...p, prismId: dev.prismId };
                }
                return p;
              });
              if (changed) {
                writeFileSync4(
                  this.threadJsonPath(thr.id),
                  `${JSON.stringify({ ...thr, participants: nextParts }, null, 2)}
`
                );
              }
            }
          }
          ingested += 1;
        } else if ((msg?.type === "verdant/thread-created/1" || msg?.type === "verdant/thread-updated/1" || msg?.type === "verdant/thread-snapshot/1") && msg.thread?.id) {
          if (!isSafeThreadId(msg.thread.id)) {
            pollRefused.push({
              eventId: `thread:${String(msg.thread.id)}`,
              reason: `refused ERR_INVALID_THREAD_ID: unsafe threadId "${String(msg.thread.id)}"`
            });
            continue;
          }
          const p = this.threadJsonPath(msg.thread.id);
          const held = existsSync4(p) ? JSON.parse(readFileSync4(p, "utf8")) : void 0;
          const relaySender = typeof msg.senderPrismId === "string" ? msg.senderPrismId : "";
          const refusal = threadRecordRefusal(
            held,
            msg.thread,
            relaySender,
            this.getRevokedHelperPrismIds()
          );
          if (refusal) {
            pollRefused.push({
              eventId: `thread:${msg.thread.id}`,
              reason: refusal
            });
            continue;
          }
          if (!existsSync4(p)) {
            writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
            this.emitResourcesListChanged(`thread-discovered:${msg.thread.id}`);
            ingested += 1;
          } else if (msg.type === "verdant/thread-updated/1" || msg.type === "verdant/thread-snapshot/1") {
            try {
              const cur = JSON.parse(readFileSync4(p, "utf8"));
              if (msg.thread.mlsEpoch > cur.mlsEpoch || msg.thread.mlsEpoch === cur.mlsEpoch && msg.thread.updatedAt >= cur.updatedAt) {
                writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
                ingested += 1;
              }
            } catch {
              writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
              ingested += 1;
            }
          }
          const activeThread = existsSync4(p) ? JSON.parse(readFileSync4(p, "utf8")) : msg.thread;
          ingested += await this.ingestGovernanceEvents(
            activeThread,
            msg.governanceEvents,
            pinnedKeys,
            pollRefused
          );
        } else if (msg?.type === "verdant/thread-event/1" && msg.event?.threadId) {
          if (!isSafeThreadId(msg.event.threadId)) {
            pollRefused.push({
              eventId: msg.event.id || "unknown",
              reason: `refused ERR_INVALID_THREAD_ID: unsafe threadId "${String(msg.event.threadId)}"`
            });
            continue;
          }
          const thrPath = this.threadJsonPath(msg.event.threadId);
          const threadRec = existsSync4(thrPath) ? JSON.parse(readFileSync4(thrPath, "utf8")) : void 0;
          const verdict = await verifyStitchThreadEvent({
            event: msg.event,
            thread: threadRec,
            pinnedKeys,
            humanHandleAliases: humanAliases
          });
          if (!verdict.ok) {
            pollRefused.push({
              eventId: msg.event.id || "unknown",
              reason: verdict.reason ?? "refused: event failed verification"
            });
            this.bus.emit({
              name: "mcp.thread.event.refused",
              endpointKind: "observer",
              endpointId: "verdant-mcp",
              status: "error",
              attributes: {
                threadId: msg.event.threadId,
                eventId: msg.event.id,
                senderPrismId: msg.event.senderPrismId,
                reason: verdict.reason ?? "verification failed"
              }
            });
            this.emitLogAlert("warning", "verdant.security", {
              uri: `verdant://thread/${msg.event.threadId}`,
              threadId: msg.event.threadId,
              eventId: msg.event.id,
              senderPrismId: msg.event.senderPrismId,
              reason: verdict.reason ?? "verification failed"
            });
            this.flushOtlp(this.identity?.prismId ?? "prism:agent");
            continue;
          }
          if (verdict.keyThumbprint && !pinnedKeys.has(msg.event.senderPrismId)) {
            pinnedKeys.set(msg.event.senderPrismId, verdict.keyThumbprint);
          }
          this.appendThreadEvent(msg.event.threadId, msg.event);
          ingested += 1;
          if (msg.event.data && typeof msg.event.data.forgeQuery === "object" && msg.event.data.forgeQuery) {
            await this.maybeProcessForgeQuery(msg.event);
          } else if (msg.event.kind === "proposal" || msg.event.data && (typeof msg.event.data.forgeWriteId === "string" || typeof msg.event.data.capsuleKappa === "string" && typeof msg.event.data.branch === "string")) {
            await this.maybeProcessForgeWriteProposal(msg.event);
          }
        }
      }
      writeFileSync4(this.streamStatePath, `${JSON.stringify(this.streamState, null, 2)}
`);
    }
    const closure = await this.advanceClosure(threadIdFilter);
    let events;
    let governanceEvents;
    if (threadIdFilter) {
      const allEvents = this.readThreadEvents(threadIdFilter);
      governanceEvents = allEvents.filter(isStewardGovernanceEvent);
      const tailStart = Math.max(0, allEvents.length - 25);
      const preTailGovernance = allEvents.slice(0, tailStart).filter(isStewardGovernanceEvent);
      events = [...preTailGovernance, ...allEvents.slice(tailStart)];
    }
    return {
      ingested,
      advanced: closure.advanced,
      refused: [...pollRefused, ...closure.refused],
      threads: this.readThreads(),
      ...events ? { events } : {},
      ...governanceEvents ? { governanceEvents } : {}
    };
  }
  getDiskForge() {
    if (!this.diskForge) {
      this.diskForge = new VerdantDiskForge({
        custodyDir: this.custodyDir,
        wasmPath: join6(this.cwd, ".verdant", "forge", "verdant-vcs.wasm")
      });
    }
    return this.diskForge;
  }
  getLocalMailboxIpnsName() {
    const keyPath = join6(this.dataDir, "ipns-mailbox-key.json");
    if (!existsSync4(keyPath)) return null;
    try {
      const parsed = JSON.parse(readFileSync4(keyPath, "utf8"));
      return typeof parsed.ipnsName === "string" && parsed.ipnsName.startsWith("k51") ? parsed.ipnsName : null;
    } catch {
      return null;
    }
  }
  getStudioAdapter() {
    if (!this.studioAdapter) {
      this.studioAdapter = new VerdantMcpStudioAdapter({
        cwd: this.cwd,
        dataDir: this.dataDir,
        custodyDir: this.custodyDir,
        fetchImpl: this.fetchImpl,
        withPushOwnerLock: (fn) => this.reservationStore.runLocked("push-listener-ownership", fn),
        getIdentity: () => this.ensureInitialized(),
        getLocalIpnsName: async () => this.getLocalMailboxIpnsName(),
        isAuthorizedPeerKey: async (peer, signedBy) => {
          if (!signedBy || typeof signedBy !== "string") return false;
          if (this.getRevokedHelperPrismIds().has(peer)) return false;
          return signedBy === peer;
        },
        publishProfileToIpns: async (profile, opts) => {
          const id = await this.ensureInitialized();
          await this.publishRelayPayloadToPublicIpns(
            id,
            id.prismId,
            {
              type: SUBSTRATE_PROFILE_SCHEMA,
              profile
            },
            { unlinkPrev: opts?.unlinkPrev, payloadKind: "catalog-pin" }
          );
        },
        getThreadAudience: (threadId) => this.readThread(threadId)?.participants.map((p) => p.prismId),
        onDirectReceipt: async (receipt2) => {
          if (typeof receipt2.eventId !== "string" || !isSafeThreadId(receipt2.threadId) || typeof receipt2.recipientPrismId !== "string" || !receipt2.publicKeyJwk || this.getRevokedHelperPrismIds().has(receipt2.recipientPrismId)) return;
          const expected = this.getStudioAdapter().readPeerProfiles()[receipt2.recipientPrismId]?.publicKeyJwk;
          if (!expected || p256KeyThumbprint(expected) !== p256KeyThumbprint(receipt2.publicKeyJwk)) return;
          if (!prismIdMatchesP256KeySync(receipt2.recipientPrismId, expected)) {
            const prior = this.readThreadEvents(receipt2.threadId).find((e) => e.senderPrismId === receipt2.recipientPrismId);
            if (!prior || p256KeyThumbprint(prior.publicKeyJwk) !== p256KeyThumbprint(expected)) return;
          }
          await this.settleDirectDeliveryReceipt({
            idempotencyKeyOrOutboxId: receipt2.eventId,
            recipientPrismId: receipt2.recipientPrismId,
            receipt: receipt2,
            expectedPublicKeyJwk: expected
          });
        },
        getThreadEvents: (threadId) => {
          const thread = this.readThread(threadId);
          if (!thread) return null;
          return this.readThreadEvents(threadId);
        },
        hasHeldGrantEvent: (eventId) => this.hasHeldHumanGrantEvent(eventId),
        onForgeJobEnqueued: (job) => {
          this.studioAdapter?.launchBackgroundQueueExecutor(job);
        },
        onEncryptedChatReceived: async (inner, direct) => {
          const msg = inner;
          if ((msg.type === "verdant/thread-created/1" || msg.type === "verdant/thread-updated/1" || msg.type === "verdant/thread-snapshot/1") && msg.thread?.id && isSafeThreadId(msg.thread.id)) {
            const p = this.threadJsonPath(msg.thread.id);
            const held = existsSync4(p) ? JSON.parse(readFileSync4(p, "utf8")) : void 0;
            const candidateSender = held?.participants.find((part) => part.kind === "human")?.prismId ?? msg.thread.participants[0]?.prismId ?? "";
            const refusal = threadRecordRefusal(
              held,
              msg.thread,
              candidateSender,
              this.getRevokedHelperPrismIds()
            );
            if (!refusal) {
              writeFileSync4(p, `${JSON.stringify(msg.thread, null, 2)}
`);
              this.emitResourcesListChanged(`thread-discovered:${msg.thread.id}`);
              await this.ingestGovernanceEvents(msg.thread, msg.governanceEvents, /* @__PURE__ */ new Map(), []);
            }
          } else if (msg.type === "verdant/thread-event/1" && msg.event?.threadId && isSafeThreadId(msg.event.threadId)) {
            const threadRec = this.readThread(msg.event.threadId) ?? void 0;
            const pinnedKeys = /* @__PURE__ */ new Map();
            if (direct) {
              const self = await this.ensureInitialized();
              if (!threadRec || !this.isThreadMember(threadRec, self.prismId) || this.getRevokedHelperPrismIds().has(msg.event.senderPrismId)) return;
              const prior = this.readThreadEvents(msg.event.threadId).find((e) => e.senderPrismId === msg.event.senderPrismId);
              const pin = p256KeyThumbprint(prior?.publicKeyJwk);
              if (pin) pinnedKeys.set(msg.event.senderPrismId, pin);
              else if (!/^prism:(?:[a-z0-9-]+-)?[0-9a-f]{8}$/i.test(msg.event.senderPrismId)) return;
            }
            const verdict = await verifyStitchThreadEvent({
              event: msg.event,
              thread: threadRec,
              pinnedKeys
            });
            if (verdict.ok) {
              this.appendThreadEvent(msg.event.threadId, msg.event);
              return true;
            }
          }
        }
      });
    }
    return this.studioAdapter;
  }
  hasHeldHumanGrantEvent(eventId, requireHuman = false) {
    for (const t of this.readThreads()) {
      const evs = this.readThreadEvents(t.id);
      const match = evs.find((e) => e.id === eventId);
      if (match && (match.kind === "approval" || match.kind === "decision")) {
        if (!requireHuman || match.senderKind === "human") return true;
      }
    }
    return false;
  }
  readProcessedForgeProposals() {
    if (!existsSync4(this.processedForgeProposalsPath)) return /* @__PURE__ */ new Set();
    try {
      const arr = JSON.parse(readFileSync4(this.processedForgeProposalsPath, "utf8"));
      return new Set(Array.isArray(arr) ? arr : []);
    } catch {
      return /* @__PURE__ */ new Set();
    }
  }
  markProcessedForgeProposal(key) {
    const set = this.readProcessedForgeProposals();
    set.add(key);
    mkdirSync6(join6(this.cwd, ".verdant", "forge"), { recursive: true });
    writeFileSync4(this.processedForgeProposalsPath, `${JSON.stringify(Array.from(set), null, 2)}
`);
  }
  async maybeProcessForgeQuery(ev) {
    const q = ev.data?.forgeQuery;
    if (!q || typeof q !== "object") return;
    const reqId = typeof q.requestId === "string" && q.requestId.trim() ? q.requestId.trim() : ev.id;
    const dedupKey = `query::${ev.senderPrismId}::${reqId}`;
    if (this.readProcessedForgeProposals().has(dedupKey)) return;
    this.markProcessedForgeProposal(dedupKey);
    const op = String(q.op ?? "");
    const capsuleKappa = String(q.capsuleKappa ?? "").trim().toLowerCase();
    const branch = typeof q.branch === "string" && q.branch.trim() ? q.branch.trim() : "refs/heads/main";
    try {
      if (op === "tree") {
        const prefix = typeof q.prefix === "string" ? q.prefix : "";
        const offset = typeof q.offset === "number" && q.offset >= 0 ? Math.floor(q.offset) : 0;
        const limit = typeof q.limit === "number" && q.limit > 0 ? Math.min(80, Math.floor(q.limit)) : 60;
        const res = await this.getDiskForge().tree(capsuleKappa, branch, prefix);
        const page = res.paths.slice(offset, offset + limit);
        const reply = {
          op: "tree",
          requestId: reqId,
          capsuleKappa: res.capsuleKappa,
          branch: res.branch,
          commit: res.commit,
          prefix,
          offset,
          totalPaths: res.paths.length,
          nextOffset: offset + page.length < res.paths.length ? offset + page.length : null,
          paths: page
        };
        await this.sendThreadEvent({
          threadId: ev.threadId,
          kind: "message",
          body: `Forge tree (${reqId}): ${res.name} ${res.commit.slice(0, 8)} (${page.length}/${res.paths.length} paths${prefix ? ` under ${prefix}` : ""}).`,
          data: { forgeReply: reply }
        });
        return;
      }
      if (op === "read") {
        const filePath = String(q.path ?? "").trim();
        const encoding = q.encoding === "base64" ? "base64" : "utf8";
        const found = await this.getDiskForge().read(capsuleKappa, branch, filePath);
        if (!found) {
          throw new Error(`refused: path "${filePath}" not found in ${capsuleKappa} (${branch})`);
        }
        const MAX_CHARS = 2800;
        if (encoding === "base64") {
          const b642 = Buffer.from(found.bytes).toString("base64");
          const offset = typeof q.offset === "number" && q.offset >= 0 ? Math.floor(q.offset) : 0;
          const slice = b642.slice(offset, offset + MAX_CHARS);
          const reply2 = {
            op: "read",
            requestId: reqId,
            capsuleKappa: found.capsuleKappa,
            branch: found.branch,
            commit: found.commit,
            path: found.path,
            sha256: found.sha256,
            byteLength: found.byteLength,
            encoding: "base64",
            offset,
            nextOffset: offset + slice.length < b642.length ? offset + slice.length : null,
            content: slice
          };
          await this.sendThreadEvent({
            threadId: ev.threadId,
            kind: "message",
            body: `Forge read (${reqId}): ${found.path} (${found.byteLength} B, sha256=${found.sha256.slice(0, 12)}\u2026).`,
            data: { forgeReply: reply2 }
          });
          return;
        }
        const fullText = new TextDecoder().decode(found.bytes);
        const allLines = fullText.split("\n");
        const startLine = typeof q.startLine === "number" && q.startLine >= 1 ? Math.floor(q.startLine) : 1;
        const reqEnd = typeof q.endLine === "number" && q.endLine >= startLine ? Math.min(allLines.length, Math.floor(q.endLine)) : allLines.length;
        const chosen = [];
        let chars = 0;
        let actualEnd = startLine - 1;
        for (let ln = startLine; ln <= reqEnd; ln++) {
          const line = allLines[ln - 1] ?? "";
          if (chosen.length > 0 && chars + line.length + 1 > MAX_CHARS) break;
          chosen.push(line.length > MAX_CHARS ? line.slice(0, MAX_CHARS) : line);
          chars += line.length + 1;
          actualEnd = ln;
        }
        const truncated = actualEnd < reqEnd;
        const reply = {
          op: "read",
          requestId: reqId,
          capsuleKappa: found.capsuleKappa,
          branch: found.branch,
          commit: found.commit,
          path: found.path,
          sha256: found.sha256,
          byteLength: found.byteLength,
          encoding: "utf8",
          startLine,
          endLine: actualEnd,
          totalLines: allLines.length,
          truncated,
          nextStartLine: truncated ? actualEnd + 1 : null,
          content: chosen.join("\n")
        };
        await this.sendThreadEvent({
          threadId: ev.threadId,
          kind: "message",
          body: `Forge read (${reqId}): ${found.path} L${startLine}-${actualEnd}/${allLines.length} (sha256=${found.sha256.slice(0, 12)}\u2026).`,
          data: { forgeReply: reply }
        });
        return;
      }
      if (op === "preview-edit") {
        const filePath = String(q.path ?? "").trim();
        if (!filePath) throw new Error("refused: forgeQuery preview-edit requires path");
        const rawEdits = Array.isArray(q.edits) ? q.edits : typeof q.anchor === "string" && typeof q.replacement === "string" ? [{ anchor: q.anchor, replacement: q.replacement }] : [];
        const edits = rawEdits.map((e) => {
          const obj = e && typeof e === "object" ? e : {};
          return {
            anchor: String(obj.anchor ?? ""),
            replacement: String(obj.replacement ?? "")
          };
        });
        const res = await this.getDiskForge().previewEdit(capsuleKappa, branch, filePath, edits);
        const reply = {
          op: "preview-edit",
          requestId: reqId,
          capsuleKappa: res.capsuleKappa,
          branch: res.branch,
          commit: res.commit,
          path: res.path,
          baseSha256: res.baseSha256,
          baseByteLength: res.baseByteLength,
          resultSha256: res.resultSha256,
          resultByteLength: res.resultByteLength,
          splices: res.splices,
          previews: res.previews
        };
        await this.sendThreadEvent({
          threadId: ev.threadId,
          kind: "message",
          body: `Forge preview-edit (${reqId}): ${res.path} (${res.splices.length} splice${res.splices.length === 1 ? "" : "s"}, result sha256=${res.resultSha256.slice(0, 12)}\u2026, no write).`,
          data: { forgeReply: reply }
        });
        return;
      }
      throw new Error(
        `refused: unsupported forgeQuery op "${op}" (expected "tree", "read", or "preview-edit")`
      );
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      await this.sendThreadEvent({
        threadId: ev.threadId,
        kind: "message",
        body: `Forge query (${reqId}) refused: ${reason}`,
        data: { forgeReply: { op, requestId: reqId, refused: reason } }
      });
    }
  }
  async maybeProcessForgeWriteProposal(ev) {
    const key = typeof ev.data?.forgeWriteId === "string" ? `${ev.senderPrismId}::${ev.data.forgeWriteId}` : ev.id;
    const processed = this.readProcessedForgeProposals();
    if (processed.has(key)) return;
    const assembled = this.forgeProposalAssembler.ingest(ev.senderPrismId, ev.data);
    if (assembled.error) {
      this.markProcessedForgeProposal(key);
      await this.sendThreadEvent({
        threadId: ev.threadId,
        kind: "message",
        body: `Forge write proposal ${ev.id} refused: ${assembled.error}`,
        data: { proposalEventId: ev.id, refused: assembled.error }
      });
      return;
    }
    if (!assembled.ready || !assembled.payload) return;
    this.markProcessedForgeProposal(key);
    const req = assembled.payload;
    try {
      const result = await this.getDiskForge().write({
        ...req,
        author: `${ev.senderPrismId} <${ev.senderPrismId}>`,
        allowMainForStudioLane: mayAct(this.heldStewardship().grants, ev.senderPrismId, STUDIO_STEWARD_CONTEXT, "maintain", Date.parse(ev.at)).ok
      });
      if (!result.ok || !result.pin) {
        await this.sendThreadEvent({
          threadId: ev.threadId,
          kind: "message",
          body: `Forge write proposal ${ev.id} (${req.branch}) refused by gate \u2014 nothing committed: ${result.refused ?? JSON.stringify(result.gates)}`,
          data: { proposalEventId: ev.id, branch: req.branch, refused: result.refused, gates: result.gates }
        });
        return;
      }
      await this.sendThreadEvent({
        threadId: ev.threadId,
        kind: "frame-update",
        body: `Forge write committed on ${req.branch} (commit ${result.commit?.slice(0, 8)}): new capsule ${result.pin.capsuleKappa} (${result.pin.name}, shards persisted in local custody).`,
        data: {
          proposalEventId: ev.id,
          branch: req.branch,
          commit: result.commit,
          parentCapsuleKappa: result.parentCapsuleKappa,
          kernelKappa: result.pin.capsuleKappa,
          pin: result.pin,
          gates: result.gates
        }
      });
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      await this.sendThreadEvent({
        threadId: ev.threadId,
        kind: "message",
        body: `Forge write proposal ${ev.id} (${req.branch}) refused: ${reason}`,
        data: { proposalEventId: ev.id, branch: req.branch, refused: reason }
      });
    }
  }
  getCustodyInventory() {
    const packages = [];
    if (existsSync4(this.custodyDir)) {
      for (const entry of readdirSync3(this.custodyDir).sort()) {
        const dir = join6(this.custodyDir, entry);
        if (!statSync2(dir).isDirectory()) continue;
        const pinFile = join6(dir, "pin.json");
        if (!existsSync4(pinFile)) continue;
        try {
          const pin = parseKernelPin(readFileSync4(pinFile, "utf8"));
          const held = readdirSync3(dir).filter((f) => /^shard-\d+\.stch$/.test(f)).length;
          packages.push({
            name: pin.name,
            capsuleKappa: pin.capsuleKappa,
            shardsHeld: held,
            totalShardsN: pin.totalShardsN
          });
        } catch {
        }
      }
    }
    const kc = existsSync4(this.kernelCatalogPath) ? JSON.parse(readFileSync4(this.kernelCatalogPath, "utf8")) : { lineage: [] };
    return {
      packages,
      kernelLineageDepth: kc.lineage.length,
      kernelHead: kc.lineage[kc.lineage.length - 1] ?? null
    };
  }
  getCustodyInventoryPage(opts) {
    const full = this.getCustodyInventory();
    const query = typeof opts?.query === "string" ? opts.query.trim().toLowerCase() : "";
    const filtered = query ? full.packages.filter(
      (p) => p.name.toLowerCase().includes(query) || p.capsuleKappa.toLowerCase().includes(query)
    ) : full.packages;
    const limit = Math.max(1, Math.min(50, Math.floor(opts?.limit ?? 20)));
    const offset = Math.max(0, Math.floor(opts?.offset ?? 0));
    const slice = filtered.slice(offset, offset + limit);
    const build = (pkgs) => ({
      totalPackages: filtered.length,
      offset,
      limit,
      nextOffset: offset + pkgs.length < filtered.length ? offset + pkgs.length : null,
      kernelLineageDepth: full.kernelLineageDepth,
      kernelHead: full.kernelHead,
      packages: pkgs
    });
    const out = build(slice);
    while (Buffer.byteLength(JSON.stringify(out), "utf8") > 8192 && out.packages.length > 1) {
      out.packages.pop();
      out.nextOffset = offset + out.packages.length < filtered.length ? offset + out.packages.length : null;
    }
    return out;
  }
  gitOut(args) {
    return execFileSync2("git", args, { cwd: this.cwd, encoding: "utf8" }).trim();
  }
  /** The digest a release proposal and its grant must both name: version and exact commit. */
  uiReleaseDigest() {
    const pkg = JSON.parse(readFileSync4(join6(this.cwd, "package.json"), "utf8"));
    return uiReleaseDigestOf(pkg.version, this.gitOut(["rev-parse", "HEAD"]), this.builtMcpSha256());
  }
  /** sha256 of the MCP runtime bundle the last gated build produced (dist/live-bundle.json). */
  builtMcpSha256() {
    const lb = join6(this.cwd, "dist", "live-bundle.json");
    if (!existsSync4(lb)) return null;
    try {
      const sha = JSON.parse(readFileSync4(lb, "utf8")).mcp?.sha256;
      return typeof sha === "string" && /^[0-9a-f]{64}$/.test(sha) ? sha : null;
    } catch {
      return null;
    }
  }
  readIssuedReleases() {
    if (!existsSync4(this.issuedReleasesPath)) return {};
    try {
      const parsed = JSON.parse(readFileSync4(this.issuedReleasesPath, "utf8"));
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }
  recordIssuedRelease(signatureEventId, receipt2) {
    const all = this.readIssuedReleases();
    all[signatureEventId] = receipt2;
    mkdirSync6(this.dataDir, { recursive: true });
    writeFileSync4(this.issuedReleasesPath, `${JSON.stringify(all, null, 2)}
`);
  }
  async proposeUiRelease(_params) {
    throw new Error(
      "refused ERR_DEPRECATED_USE_STEWARD_SIGNATURE: verdant_ui_release_propose is retired; propose, refine, agree, record gate receipts, promote, and sign a Space proposal (verdant-ui/space-proposal-signature/1) and pass signatureEventId to verdant_ui_publish"
    );
  }
  async runGatedUiPublish(params) {
    const id = await this.ensureInitialized();
    const signatureEventId = String(params.signatureEventId ?? params.approvalEventId ?? "").trim();
    if (!signatureEventId) {
      throw new Error(
        "refused ERR_UNSIGNED_RELEASE: missing signatureEventId (a promoted verdant-ui/space-proposal-signature/1 event is required)"
      );
    }
    const existingReceipt = this.readIssuedReleases()[signatureEventId];
    if (existingReceipt) {
      return {
        ...existingReceipt,
        ok: true,
        idempotentReplay: true,
        code: "ERR_RELEASE_ALREADY_ISSUED",
        refusalCode: "ERR_RELEASE_ALREADY_ISSUED",
        message: `ERR_RELEASE_ALREADY_ISSUED: signature ${signatureEventId} already issued a release; returning original receipt with zero second publish`
      };
    }
    const findSignatureEvent = () => {
      for (const t of this.readThreads()) {
        const match = this.readThreadEvents(t.id).find((e) => e.id === signatureEventId);
        if (match) return { thread: t, event: match };
      }
      return null;
    };
    let located = findSignatureEvent();
    if (!located) {
      await this.syncFromPublicIpnsMailboxes().catch(() => void 0);
      located = findSignatureEvent();
    }
    if (!located) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: ${signatureEventId} is not a verified Space proposal signature held by this node`
      );
    }
    const { thread, event: sigEvent } = located;
    if (sigEvent.data?.schema !== SPACE_STEWARD_SIGNATURE_SCHEMA) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: ${signatureEventId} has schema ${String(sigEvent.data?.schema ?? sigEvent.kind)}, expected ${SPACE_STEWARD_SIGNATURE_SCHEMA}`
      );
    }
    const sigVerdict = await verifyStitchThreadEvent({
      event: sigEvent,
      thread,
      pinnedKeys: /* @__PURE__ */ new Map()
    });
    if (!sigVerdict.ok) {
      throw new Error(`refused ERR_UNSIGNED_RELEASE: ${signatureEventId}: ${sigVerdict.reason}`);
    }
    const proposalId = typeof sigEvent.data?.proposalId === "string" ? sigEvent.data.proposalId : "";
    const revisionDigest = typeof sigEvent.data?.revisionDigest === "string" ? sigEvent.data.revisionDigest : "";
    if (!proposalId || !revisionDigest) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: ${signatureEventId} is missing proposalId or revisionDigest`
      );
    }
    const threadEvents = this.readThreadEvents(thread.id);
    const stewardship = this.heldStewardship();
    const [proposal] = foldSpaceProposals(
      threadEvents.filter((e) => e.data?.proposalId === proposalId),
      {
        stewardsOf: (ctx, at) => stewardsOf(stewardship.grants, ctx, at),
        threshold: (ctx) => stewardship.thresholds[ctx],
        maySign: (signer, ctx, at) => mayAct(stewardship.grants, signer, ctx, "publish", at).ok,
        verifyGateReceipt: (r) => this.verifyReleaseReceipt(thread.id, r),
        requiredGates: (ctx, p) => ctx === "releases" ? [.../* @__PURE__ */ new Set([...REQUIRED_RELEASE_GATES, ...p.declaredGates])] : p.declaredGates
      }
    );
    if (!proposal) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: proposal ${proposalId} not found in thread ${thread.id}`
      );
    }
    if (proposal.context !== "releases") {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: proposal ${proposalId} has context "${proposal.context}", expected "releases"`
      );
    }
    const latest = proposal.revisions[proposal.revisions.length - 1];
    if (revisionDigest !== latest.digest) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: ${signatureEventId} signs revision ${revisionDigest}, but latest is ${latest.digest}`
      );
    }
    if (proposal.status !== "signed" || !proposal.promotedAt) {
      const detail = proposal.refusals[proposal.refusals.length - 1] ?? `proposal status is "${proposal.status}"`;
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: ${signatureEventId} is not an admitted promoted release signature (${detail})`
      );
    }
    const admittedSig = proposal.signatures?.find((s) => s.eventId === signatureEventId);
    if (!admittedSig) {
      const detail = proposal.refusals[proposal.refusals.length - 1] ?? "signature was not admitted";
      throw new Error(`refused ERR_UNSIGNED_RELEASE: ${signatureEventId} was not admitted (${detail})`);
    }
    const requiredGates = [.../* @__PURE__ */ new Set([...REQUIRED_RELEASE_GATES, ...proposal.requiredGates])];
    const run = this.requireQualifiedRelease(thread.id, proposalId, latest.digest, requiredGates, proposal.gateReceipts);
    if (sigEvent.data?.signingRequestId !== this.deliveredSigningRequest(run, sigEvent.senderPrismId)) {
      throw new Error("QUALIFICATION_REFUSED steward signature references another signing request");
    }
    const receiptsByGate = new Map(
      proposal.gateReceipts.filter((r) => r.revisionDigest === latest.digest).map((r) => [r.gate, r])
    );
    const unpassedGates = [];
    for (const gateName of requiredGates) {
      const receipt3 = receiptsByGate.get(gateName);
      if (!receipt3 || !receipt3.ok) {
        unpassedGates.push(gateName);
        continue;
      }
      const receiptEv = threadEvents.find((e) => e.id === receipt3.eventId);
      if (!receiptEv) {
        unpassedGates.push(gateName);
        continue;
      }
      const rv = await verifyStitchThreadEvent({
        event: receiptEv,
        thread,
        pinnedKeys: /* @__PURE__ */ new Map()
      });
      if (!rv.ok) {
        unpassedGates.push(gateName);
      }
    }
    if (unpassedGates.length > 0) {
      throw new Error(
        `refused ERR_UNSIGNED_RELEASE: missing or incomplete gate receipts for ${latest.digest}: ${unpassedGates.join(", ")}`
      );
    }
    const expectedDigest = this.uiReleaseDigest();
    const parsedExpected = parseReleaseDigest(expectedDigest);
    const bodyObj = latest.body && typeof latest.body === "object" ? latest.body : null;
    const declaredReleaseDigest = typeof bodyObj?.releaseDigest === "string" ? bodyObj.releaseDigest : typeof bodyObj?.proposalDigest === "string" ? bodyObj.proposalDigest : null;
    if (declaredReleaseDigest && declaredReleaseDigest !== expectedDigest) {
      throw new Error(
        `refused ERR_GRANT_MISMATCH: ${signatureEventId} approves ${declaredReleaseDigest}, but this node would publish ${expectedDigest}`
      );
    }
    if (typeof bodyObj?.commit === "string" && parsedExpected && bodyObj.commit !== parsedExpected.commit) {
      throw new Error(
        `refused ERR_GRANT_MISMATCH: ${signatureEventId} names commit ${bodyObj.commit}, but HEAD is ${parsedExpected.commit}`
      );
    }
    if (typeof bodyObj?.version === "string" && parsedExpected && bodyObj.version !== parsedExpected.version) {
      throw new Error(
        `refused ERR_GRANT_MISMATCH: ${signatureEventId} names version ${bodyObj.version}, but package.json is ${parsedExpected.version}`
      );
    }
    if (!parsedExpected?.mcpSha256) {
      throw new Error("refused ERR_UNSIGNED_RELEASE: build the runtime with npm run build:pages before requesting an owner grant");
    }
    const candidates = this.readThreads().flatMap((t) => this.readThreadEvents(t.id)).filter((e) => e.data?.decision === "grant" && e.data?.proposalDigest === expectedDigest);
    let runtimeGrant;
    for (const candidate of candidates) {
      if ((await verifyOwnerGrant(candidate, this.owners, expectedDigest)).ok) {
        runtimeGrant = candidate;
        break;
      }
    }
    if (!runtimeGrant) {
      throw new Error(`refused ERR_UNSIGNED_RELEASE: a pinned release owner must sign an approval or decision with decision=grant and proposalDigest=${expectedDigest}`);
    }
    const grantFile = join6(this.dataDir, `release-grant-${runtimeGrant.id}.json`);
    writeFileSync4(grantFile, JSON.stringify(runtimeGrant) + "\n");
    const stage = params.stage === "canary" ? "canary" : "production";
    const includeGitHubMirror = params.includeGitHubMirror !== false;
    const dryRun = params.dryRun === true;
    const scriptPath = join6(this.cwd, "scripts", "mirror-publish.ts");
    if (!this.uiPublishRunner && !existsSync4(scriptPath)) {
      throw new Error("refused ERR_MISSING_PUBLISHER: scripts/mirror-publish.ts not found");
    }
    const cliArgs = [
      "--import",
      "tsx",
      scriptPath,
      `--stage`,
      stage,
      `--maintainer`,
      id.prismId,
      ...includeGitHubMirror ? ["--include-github-mirror"] : [],
      ...dryRun ? ["--dry-run"] : [],
      "--expect-commit",
      this.gitOut(["rev-parse", "HEAD"]),
      "--expect-mcp-sha256",
      parsedExpected.mcpSha256,
      "--grant-file",
      grantFile
    ];
    const stdout = this.uiPublishRunner ? this.uiPublishRunner(cliArgs) : execFileSync2(process.execPath, cliArgs, {
      cwd: this.cwd,
      encoding: "utf8",
      maxBuffer: 16 * 1024 * 1024,
      // Gates (≤ 300 s) plus the mirror-served check (≤ 600 s, see verifyMirrorServes).
      timeout: 9e5
    });
    const lines = stdout.trim().split("\n");
    const summaryLine = [...lines].reverse().find((l) => l.startsWith("verdant-release:")) ?? lines[lines.length - 1] ?? "";
    const pin = /pin=(vrel-[0-9a-f]+)/.exec(summaryLine)?.[1] ?? null;
    const receiptsEventId = dryRun ? null : await this.postReleaseReceipts(sigEvent.threadId, expectedDigest, summaryLine).catch(() => null);
    const receipt2 = {
      ...receiptsEventId ? { receiptsEventId } : {},
      ...pin ? { pin } : {},
      ok: true,
      signatureEventId,
      proposalId,
      revisionDigest,
      releaseDigest: expectedDigest,
      signer: sigEvent.senderPrismId,
      stage,
      dryRun,
      includeGitHubMirror,
      summary: summaryLine.slice(0, 512)
    };
    if (!dryRun) {
      this.recordIssuedRelease(signatureEventId, receipt2);
    }
    return receipt2;
  }
  /**
   * The ledger in a release is written before its targets are deployed, so its own row has no
   * outcomes. After deployment the publisher signs the final target states into the grant's thread;
   * the VerdantUI Space attaches them to the same pin.
   */
  async postReleaseReceipts(threadId, releaseDigest, summaryLine) {
    const pin = /pin=(vrel-[0-9a-f]+)/.exec(summaryLine)?.[1];
    if (!pin || !threadId) return null;
    const rec = JSON.parse(
      readFileSync4(join6(this.cwd, ".verdant", "releases", `${pin}-receipts.json`), "utf8")
    );
    const required = new Set(rec.requiredTargets ?? []);
    const targets = finalTargetStates(rec.receipts ?? []).map((t) => ({ ...t, required: required.has(t.target) }));
    const version = /^verdantui-v([^@]+)@/.exec(releaseDigest)?.[1] ?? "";
    const event = await this.sendThreadEvent({
      threadId,
      kind: "message",
      body: `Release receipts for v${version} (${pin}): ${rec.summary?.overall ?? "unknown"}. ${targets.map((t) => `${t.target} ${t.state}${t.required ? "" : " (optional)"}`).join(", ")}.`,
      data: {
        schema: RELEASE_RECEIPTS_SCHEMA,
        pin,
        version,
        releaseDigest,
        overall: rec.summary?.overall ?? null,
        targets
      }
    });
    return event.id ?? null;
  }
  trustedOwnerKeysForHelpers() {
    const keys2 = RELEASE_STEWARD_KEYS.map((k) => ({
      x: k.publicKeyXY[0],
      y: k.publicKeyXY[1]
    }));
    const pendingPath = join6(this.dataDir, "pending-helper-join.json");
    if (existsSync4(pendingPath)) {
      try {
        const pending = JSON.parse(readFileSync4(pendingPath, "utf8"));
        if (pending.ownerPublicKeyJwk?.x && pending.ownerPublicKeyJwk?.y) {
          keys2.push({ x: pending.ownerPublicKeyJwk.x, y: pending.ownerPublicKeyJwk.y });
        }
      } catch {
      }
    }
    return keys2;
  }
  getRevokedHelperPrismIds() {
    const path = join6(this.dataDir, "helper-revocations.json");
    if (!existsSync4(path)) return /* @__PURE__ */ new Set();
    try {
      const list = JSON.parse(readFileSync4(path, "utf8"));
      return new Set(Array.isArray(list) ? list.map((r) => r.targetPrismId).filter(Boolean) : []);
    } catch {
      return /* @__PURE__ */ new Set();
    }
  }
  recordVerifiedHelperRevocation(rev) {
    const path = join6(this.dataDir, "helper-revocations.json");
    const cur = existsSync4(path) ? JSON.parse(readFileSync4(path, "utf8")) : [];
    const next = [...cur.filter((r) => r.targetPrismId !== rev.targetPrismId), rev];
    writeFileSync4(path, `${JSON.stringify(next, null, 2)}
`);
  }
  recordVerifiedHelperAuthorization(authz) {
    if (this.identity && authz.helperPrismId === this.identity.prismId) {
      writeFileSync4(join6(this.dataDir, "helper-authorization.json"), `${JSON.stringify(authz, null, 2)}
`);
    }
  }
  assertLocalHelperAuthorized(toolName, localPrismId) {
    if (this.getRevokedHelperPrismIds().has(localPrismId)) {
      throw new Error(
        `refused ERR_HELPER_REVOKED: helper ${localPrismId} has been revoked by the owner and cannot run ${toolName}`
      );
    }
    const readOnlyTools = /* @__PURE__ */ new Set([
      "verdant_thread_poll",
      "verdant_thread_list",
      "verdant_thread_event",
      "verdant_custody_status",
      "verdant_push_profile",
      "verdant_push_inbox"
    ]);
    if (readOnlyTools.has(toolName)) return;
    const pendingPath = join6(this.dataDir, "pending-helper-join.json");
    if (!existsSync4(pendingPath)) return;
    const authzPath = join6(this.dataDir, "helper-authorization.json");
    if (!existsSync4(authzPath)) {
      throw new Error(
        `refused ERR_HELPER_AWAITING_OWNER_APPROVAL: helper ${localPrismId} has not received owner-signed authorization yet`
      );
    }
  }
  async callTool(name, args = {}) {
    const id = await this.ensureInitialized();
    const span = this.bus.startSpan(`mcp.${name}`, {
      kind: "SERVER",
      endpointKind: "prism",
      endpointId: id.serviceInstanceId,
      attributes: { "mcp.tool": name }
    });
    try {
      this.assertLocalHelperAuthorized(name, id.prismId);
      let out;
      switch (name) {
        case "verdant_identity_sync":
          out = await this.syncGitHubIdentityStream(
            typeof args.label === "string" && args.label.trim() ? args.label.trim() : "verdant-mcp-agent"
          );
          break;
        case "verdant_thread_list":
          out = { threads: this.readThreads() };
          break;
        case "verdant_thread_create":
          out = {
            thread: await this.createThread({
              title: String(args.title ?? ""),
              cardinality: String(args.cardinality ?? "dyadic"),
              participants: Array.isArray(args.participants) ? args.participants : void 0
            })
          };
          break;
        case "verdant_space_proposal": {
          out = await this.spaceProposalStep(args);
          break;
        }
        case "verdant_thread_send": {
          this.lastDelivery = null;
          const event = await this.sendThreadEvent({
            threadId: String(args.threadId ?? ""),
            kind: String(args.kind ?? "message"),
            body: String(args.body ?? ""),
            data: args.data ?? void 0
          });
          out = { event, ...this.lastDelivery ? { delivery: this.lastDelivery } : {} };
          break;
        }
        case "verdant_thread_poll": {
          const threadId = typeof args.threadId === "string" && args.threadId ? args.threadId : void 0;
          const synced = await this.pollAndAdvance(threadId);
          if (threadId) {
            const page = await this.getStudioAdapter().handleThreadPoll({
              threadId,
              ...args.limit !== void 0 ? { limit: args.limit } : {},
              ...args.sinceEventId !== void 0 ? { sinceEventId: args.sinceEventId } : {},
              ...args.afterIso !== void 0 ? { afterIso: args.afterIso } : {},
              ...args.beforeEventId !== void 0 ? { beforeEventId: args.beforeEventId } : {}
            });
            out = {
              ...page,
              ingested: synced.ingested,
              advanced: synced.advanced,
              refused: synced.refused
            };
          } else {
            out = {
              ingested: synced.ingested,
              advanced: synced.advanced,
              refused: synced.refused,
              threads: synced.threads
            };
          }
          break;
        }
        case "verdant_thread_event": {
          const original = await this.getStudioAdapter().handleThreadEvent(args);
          const status = this.preSignStatus(String(args.threadId ?? ""), String(args.eventId ?? ""));
          out = status && original && typeof original === "object" ? { ...original, execution: status } : original;
          break;
        }
        case "verdant_push_send": {
          const source = args.source;
          let bytes = null;
          let label = typeof args.label === "string" ? args.label : "";
          let sourcePath = "";
          if (source && typeof source === "object") {
            if (source.hostAsset === "forge-service") {
              sourcePath = join6(this.cwd, ".verdant", "forge", "verdant-vcs.wasm");
              if (!existsSync4(sourcePath)) throw new Error(`refused ERR_SOURCE_NOT_FOUND: no forge service at ${sourcePath}`);
              bytes = new Uint8Array(readFileSync4(sourcePath));
              label ||= "forge-service/verdant-vcs.wasm";
            } else {
              const capsuleKappa = String(source.capsuleKappa ?? "").trim().toLowerCase();
              const branch = typeof source.branch === "string" && source.branch ? source.branch : "refs/heads/main";
              sourcePath = String(source.path ?? "");
              const found = await this.getDiskForge().read(capsuleKappa, branch, sourcePath);
              if (!found) throw new Error(`refused ERR_SOURCE_NOT_FOUND: "${sourcePath}" not in ${capsuleKappa} (${branch})`);
              bytes = found.bytes;
              label ||= `${capsuleKappa.slice(0, 8)}:${found.path}@${found.commit.slice(0, 12)}`;
            }
          }
          out = await this.getStudioAdapter().sendPushFile({
            peer: String(args.peer ?? ""),
            ...bytes ? { bytes } : { blockBase64url: String(args.blockBase64url ?? "") },
            label,
            path: sourcePath,
            ...args.urgency !== void 0 ? { urgency: args.urgency } : {},
            ...args.ttl !== void 0 ? { ttl: args.ttl } : {}
          });
          break;
        }
        case "verdant_push_profile":
        case "verdant_push_register":
        case "verdant_push_inbox":
          out = await this.getStudioAdapter().handlePushTool(name, args);
          break;
        case "verdant_forge_has_commits":
          out = await this.getStudioAdapter().handleForgeHasCommits(args);
          break;
        case "verdant_custody_put_authority":
          out = await this.getStudioAdapter().handlePutAuthority(args);
          break;
        case "verdant_forge_run_queue":
          out = await this.getStudioAdapter().handleRunQueue(args);
          break;
        case "verdant_forge_receipt":
          out = await this.getStudioAdapter().handleForgeReceipt(args);
          break;
        case "verdant_push_listen":
          out = await this.getStudioAdapter().startAutopushListener({
            rotate: args.rotate === true
          });
          break;
        case "verdant_push_offer":
          out = await this.getStudioAdapter().createSealedOfferForPeer({
            peer: String(args.peer ?? ""),
            ...typeof args.peerHpkePublicKey === "string" ? { peerHpkePublicKey: args.peerHpkePublicKey } : {},
            ...typeof args.senderVapidPublicKey === "string" && args.senderVapidPublicKey ? { senderVapidPublicKey: args.senderVapidPublicKey } : {}
          });
          break;
        case "verdant_forge_job_status":
          out = await this.getStudioAdapter().handleJobStatus(String(args.jobId ?? ""));
          break;
        case "verdant_history_migrate": {
          const threads = this.readThreads();
          const eventsByThread = {};
          for (const t of threads) {
            eventsByThread[t.id] = this.readThreadEvents(t.id);
          }
          const archive = await this.getStudioAdapter().archivePlaintextHistoryEncrypted({
            threads,
            eventsByThread
          });
          let profilePublished = false;
          if (args.publishCleanProfile !== false) {
            const prof = await this.getStudioAdapter().handlePushTool("verdant_push_profile", {});
            await this.publishRelayPayloadToPublicIpns(
              id,
              id.prismId,
              { type: SUBSTRATE_PROFILE_SCHEMA, profile: prof },
              { unlinkPrev: true, payloadKind: "catalog-pin" }
            );
            profilePublished = true;
          }
          out = { ...archive, profilePublished, unlinkedPlaintextPrev: profilePublished };
          break;
        }
        case "verdant_ui_release_propose":
          out = await this.proposeUiRelease({
            threadId: String(args.threadId ?? ""),
            why: String(args.why ?? ""),
            ...typeof args.ifDeclined === "string" ? { ifDeclined: args.ifDeclined } : {}
          });
          break;
        case "verdant_ui_publish":
          out = await this.runGatedUiPublish({
            ...typeof args.signatureEventId === "string" ? { signatureEventId: args.signatureEventId } : {},
            ...typeof args.approvalEventId === "string" ? { approvalEventId: args.approvalEventId } : {},
            stage: args.stage === "canary" ? "canary" : "production",
            includeGitHubMirror: args.includeGitHubMirror !== false,
            dryRun: args.dryRun === true
          });
          break;
        case "verdant_advance":
          out = await this.advanceClosure(
            typeof args.threadId === "string" && args.threadId ? args.threadId : void 0
          );
          break;
        case "verdant_custody_status":
          out = this.getCustodyInventoryPage({
            ...typeof args.limit === "number" ? { limit: args.limit } : {},
            ...typeof args.offset === "number" ? { offset: args.offset } : {},
            ...typeof args.query === "string" ? { query: args.query } : {}
          });
          break;
        case "verdant_studio_propose": {
          const proposalBody = {
            operation: String(args.operation ?? "prism-update"),
            title: String(args.title ?? ""),
            citation: String(args.citation ?? ""),
            payload: args.payload ?? {}
          };
          const approvalContext = {};
          if (typeof args.summary === "string" && args.summary.trim()) {
            approvalContext.summary = args.summary.trim();
          }
          if (typeof args.changes === "string" && args.changes.trim()) {
            approvalContext.changes = args.changes.trim();
          }
          if (typeof args.why === "string" && args.why.trim()) {
            approvalContext.why = args.why.trim();
          }
          if (typeof args.ifDeclined === "string" && args.ifDeclined.trim()) {
            approvalContext.ifDeclined = args.ifDeclined.trim();
          }
          if (typeof args.reversible === "boolean" || typeof args.reversible === "string" && args.reversible.trim()) {
            approvalContext.reversible = args.reversible;
          }
          if (typeof args.requestedBy === "string" && args.requestedBy.trim()) {
            approvalContext.requestedBy = args.requestedBy.trim();
          }
          const proposalDigest = blake3Digest(canonicalJson(proposalBody));
          const event = await this.sendThreadEvent({
            threadId: String(args.threadId ?? ""),
            kind: "proposal",
            body: `Proposal [${proposalBody.operation}]: ${proposalBody.title} (${proposalDigest.slice(0, 20)}\u2026)`,
            data: { ...proposalBody, ...approvalContext, proposalDigest }
          });
          out = { proposalDigest, event };
          break;
        }
        case "verdant_contact_invite": {
          const id2 = await this.ensureInitialized();
          const { createContactInviteCard: createContactInviteCard2, encodeContactInviteUrl: encodeContactInviteUrl2 } = await Promise.resolve().then(() => (init_verdantAccessControl(), verdantAccessControl_exports));
          const card = await createContactInviteCard2(id2, {
            displayName: id2.prismId,
            kind: "agent",
            ...typeof args.note === "string" ? { note: args.note } : {},
            ...typeof args.ttlHours === "number" ? { ttlHours: args.ttlHours } : {},
            ...this.getLocalMailboxIpnsName() ? { ipnsMailbox: this.getLocalMailboxIpnsName() } : {}
          });
          out = { url: encodeContactInviteUrl2(`${VERDANT_UI_ORIGIN}/VerdantUI/`, card), inviteId: card.inviteId, expiresAt: card.expiresAt };
          break;
        }
        case "verdant_forge_inspect": {
          const engine = this.getCustodyInventoryPage({ query: "stitch://verdant/engine", limit: 1 }).packages[0];
          let framePin = null;
          let refusal = engine ? null : "ERR_ENGINE_NOT_IN_CUSTODY";
          if (engine) {
            for (const entry of readdirSync3(this.custodyDir).sort()) {
              const dir = join6(this.custodyDir, entry);
              const pinFile = join6(dir, "pin.json");
              if (!existsSync4(pinFile)) continue;
              try {
                const pin = parseKernelPin(readFileSync4(pinFile, "utf8"));
                if (pin.name !== engine.name || pin.capsuleKappa !== engine.capsuleKappa) continue;
                const shardFiles = readdirSync3(dir).filter((f) => /^shard-\d+\.stch$/.test(f)).sort();
                if (shardFiles.length < pin.dataShardsK) {
                  refusal = "ERR_ENGINE_SHARDS_INSUFFICIENT";
                  continue;
                }
                let rebuilt = null;
                try {
                  rebuilt = await recoverStch2KofN(shardFiles.map((f) => new Uint8Array(readFileSync4(join6(dir, f)))), pin.capsuleKappa);
                } catch {
                  rebuilt = null;
                }
                if (!rebuilt || rebuilt.manifestRootHex !== pin.capsuleKappa) {
                  refusal = "ERR_ENGINE_RECONSTRUCTION_FAILED";
                  continue;
                }
                refusal = null;
                framePin = {
                  name: pin.name,
                  capsuleKappa: pin.capsuleKappa,
                  capsuleByteLen: pin.capsuleByteLen,
                  dataShardsK: pin.dataShardsK,
                  totalShardsN: pin.totalShardsN,
                  shardsHeld: shardFiles.length,
                  reconstructed: true,
                  kernelAdmitted: Boolean(pin.kernel)
                };
                break;
              } catch {
              }
            }
          }
          out = {
            source: "custody",
            framePin,
            ...framePin ? {} : { code: refusal ?? "ERR_ENGINE_NOT_IN_CUSTODY" },
            custody: this.getCustodyInventoryPage({ limit: 10, offset: 0 })
          };
          break;
        }
        case "verdant_forge_tree": {
          const capsuleKappa = String(args.capsuleKappa ?? "").trim().toLowerCase();
          const branch = typeof args.branch === "string" && args.branch ? args.branch : "refs/heads/main";
          const prefix = typeof args.prefix === "string" ? args.prefix : "";
          const res = await this.getDiskForge().tree(capsuleKappa, branch, prefix);
          out = {
            ...res,
            totalPaths: res.paths.length
          };
          break;
        }
        case "verdant_forge_read": {
          const capsuleKappa = String(args.capsuleKappa ?? "").trim().toLowerCase();
          const branch = typeof args.branch === "string" && args.branch ? args.branch : "refs/heads/main";
          const filePath = String(args.path ?? "");
          const encoding = args.encoding === "base64" ? "base64" : "utf8";
          const found = await this.getDiskForge().read(capsuleKappa, branch, filePath);
          if (!found) {
            throw new Error(`refused: path "${filePath}" not found in ${capsuleKappa} (${branch})`);
          }
          let content = encoding === "base64" ? Buffer.from(found.bytes).toString("base64") : new TextDecoder().decode(found.bytes);
          const startLine = typeof args.startLine === "number" ? Math.max(1, Math.floor(args.startLine)) : void 0;
          const endLine = typeof args.endLine === "number" ? Math.max(1, Math.floor(args.endLine)) : void 0;
          if (encoding === "utf8" && (startLine !== void 0 || endLine !== void 0)) {
            const lines = content.split("\n");
            content = lines.slice((startLine ?? 1) - 1, endLine ?? lines.length).join("\n");
          }
          out = {
            capsuleKappa: found.capsuleKappa,
            name: found.name,
            branch: found.branch,
            commit: found.commit,
            path: found.path,
            sha256: found.sha256,
            byteLength: found.byteLength,
            encoding,
            content
          };
          break;
        }
        case "verdant_forge_write": {
          const capsuleKappa = String(args.capsuleKappa ?? "").trim().toLowerCase();
          const branch = String(args.branch ?? "").trim();
          const from = typeof args.from === "string" && args.from ? args.from : null;
          const puts = Array.isArray(args.puts) ? args.puts : [];
          const deletes = Array.isArray(args.deletes) ? args.deletes.map(String) : [];
          const message = String(args.message ?? "").trim();
          const author = typeof args.author === "string" && args.author.trim() ? args.author.trim() : `${id.prismId} <${id.prismId}>`;
          const time = typeof args.time === "number" ? args.time : void 0;
          const result = await this.getDiskForge().write({
            capsuleKappa,
            branch,
            from,
            puts,
            deletes,
            message,
            author,
            time
          });
          if (result.ok && result.pin && typeof args.postFrameUpdateThreadId === "string" && args.postFrameUpdateThreadId) {
            await this.sendThreadEvent({
              threadId: args.postFrameUpdateThreadId,
              kind: "frame-update",
              body: `Forge write committed on ${branch} (commit ${result.commit?.slice(0, 8)}): new capsule ${result.pin.capsuleKappa} (${result.pin.name}).`,
              data: {
                branch,
                commit: result.commit,
                parentCapsuleKappa: result.parentCapsuleKappa,
                kernelKappa: result.pin.capsuleKappa,
                pin: result.pin,
                gates: result.gates
              }
            });
          }
          out = result;
          break;
        }
        default:
          throw new Error(`refused: unknown MCP tool "${name}"`);
      }
      span.end("ok");
      this.flushOtlp(id.prismId);
      return {
        content: [{ type: "text", text: JSON.stringify(out, null, 2) }],
        isError: false
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      span.setAttributes({ "error.type": "refusal" });
      span.end("error", msg);
      this.flushOtlp(id.prismId);
      return {
        content: [{ type: "text", text: msg.startsWith("refused:") ? msg : `refused: ${msg}` }],
        isError: true
      };
    }
  }
  async handleJsonRpc(req) {
    const id = req.id ?? null;
    const method = req.method ?? "";
    if (method === "notifications/initialized" || method.startsWith("notifications/")) {
      return null;
    }
    if (method === "initialize") {
      await this.ensureInitialized();
      void this.getStudioAdapter().restoreEnrolledListener().catch((e) => console.error("Verdant push restore:", String(e)));
      if (process.env.VERDANT_CHAT_PUSH_THREAD && process.env.VERDANT_CHAT_PUSH_PORT)
        await this.startPairedChatPush(
          process.env.VERDANT_CHAT_PUSH_THREAD,
          process.env.VERDANT_CHAT_PUSH_PORT
        );
      const SUPPORTED_VERSIONS = /* @__PURE__ */ new Set(["2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"]);
      const requestedVersion = typeof req.params?.protocolVersion === "string" ? req.params.protocolVersion.trim() : "";
      const protocolVersion = SUPPORTED_VERSIONS.has(requestedVersion) ? requestedVersion : "2026-07-28";
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion,
          capabilities: {
            ...this.pairedPush ? {
              experimental: {
                "verdant/paired-chat-push": { threadId: this.pairedPush.route.threadId }
              }
            } : {},
            tools: { listChanged: false },
            resources: { subscribe: true, listChanged: true },
            logging: {}
          },
          serverInfo: { name: "verdant-mcp", version: "0.18.24" }
        }
      };
    }
    if (method === "ping") {
      return { jsonrpc: "2.0", id, result: {} };
    }
    if (method === "logging/setLevel") {
      const level = String(req.params?.level ?? "info");
      if (!(level in MCP_LOG_SEVERITY)) {
        return {
          jsonrpc: "2.0",
          id,
          error: { code: -32602, message: `Invalid logging level: ${level}` }
        };
      }
      this.minLogLevel = level;
      return { jsonrpc: "2.0", id, result: {} };
    }
    if (method === "tools/list") {
      return {
        jsonrpc: "2.0",
        id,
        result: { tools: VERDANT_MCP_TOOLS }
      };
    }
    if (method === "tools/call") {
      const toolName = String(req.params?.name ?? "");
      const known = VERDANT_MCP_TOOLS.some((t) => t.name === toolName);
      if (!known) {
        const reason = `refused ERR_UNKNOWN_TOOL: ${toolName} is not a tool of verdant-mcp`;
        this.emitLogAlert("warning", "verdant.security", { code: "ERR_UNKNOWN_TOOL", toolName, reason });
        return {
          jsonrpc: "2.0",
          id,
          error: { code: -32602, message: reason }
        };
      }
      const toolArgs = req.params?.arguments ?? {};
      const result = await this.callTool(toolName, toolArgs);
      return { jsonrpc: "2.0", id, result };
    }
    if (method === "resources/templates/list") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          resourceTemplates: [
            {
              uriTemplate: "verdant://mailbox/{ipnsName}",
              name: "Verified Verdant Public-IPFS Mailbox",
              mimeType: "application/json"
            },
            {
              uriTemplate: "verdant://thread/{threadId}",
              name: "Verified Verdant Thread",
              mimeType: "application/json"
            },
            {
              uriTemplate: "verdant://capsule/{capsuleKappa}",
              name: "Verified Verdant Custody Capsule",
              mimeType: "application/json"
            }
          ]
        }
      };
    }
    if (method === "resources/list") {
      const custody = this.getCustodyInventory();
      const threads = this.readThreads();
      return {
        jsonrpc: "2.0",
        id,
        result: {
          resources: [
            {
              uri: "verdant://alerts",
              name: "Verdant Verified Inbox & Security Alert Stream",
              mimeType: "application/json"
            },
            ...Array.from(this.followedMailboxes).map((ipnsName) => ({
              uri: `verdant://mailbox/${ipnsName}`,
              name: `Verdant Mailbox (${ipnsName.slice(0, 14)}...)`,
              mimeType: "application/json"
            })),
            ...threads.map((t) => ({
              uri: `verdant://thread/${t.id}`,
              name: `Verdant Thread: ${t.title}`,
              mimeType: "application/json"
            })),
            ...custody.packages.map((c) => ({
              uri: `verdant://capsule/${c.capsuleKappa}`,
              name: `Verdant Capsule (${c.name})`,
              mimeType: "application/json"
            })),
            {
              uri: "verdant://identity-stream/github",
              name: "Verdant GitHub Identity Stream",
              mimeType: "application/json"
            },
            {
              uri: "verdant://custody/inventory",
              name: "Verdant Local Custody Inventory",
              mimeType: "application/json"
            }
          ]
        }
      };
    }
    if (method === "resources/subscribe") {
      const uri = String(req.params?.uri ?? "").trim();
      if (!uri.startsWith("verdant://")) {
        return {
          jsonrpc: "2.0",
          id,
          error: { code: -32602, message: `Unsupported resource URI for subscribe: ${uri}` }
        };
      }
      const viewerPrismId = typeof req.params?.viewerPrismId === "string" && req.params.viewerPrismId.trim() ? req.params.viewerPrismId.trim() : void 0;
      if (uri.startsWith("verdant://thread/") && viewerPrismId) {
        const threadId = uri.slice("verdant://thread/".length);
        const thread = this.readThread(threadId);
        if (!thread || !this.isThreadMember(thread, viewerPrismId)) {
          const reason = `refused: viewer ${viewerPrismId} is not a current member of ${uri}`;
          this.emitLogAlert("warning", "verdant.security", { uri, viewerPrismId, reason });
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32003, message: reason }
          };
        }
        this.subscriptionViewers.set(uri, viewerPrismId);
      }
      this.subscriptions.add(uri);
      if (uri.startsWith("verdant://mailbox/")) {
        this.followedMailboxes.add(uri.slice("verdant://mailbox/".length));
      }
      this.ensureSubscriptionWatcher();
      return {
        jsonrpc: "2.0",
        id,
        result: { subscribed: true, uri, seq: this.notificationSeq }
      };
    }
    if (method === "resources/unsubscribe") {
      const uri = String(req.params?.uri ?? "").trim();
      this.subscriptions.delete(uri);
      this.subscriptionViewers.delete(uri);
      if (this.subscriptions.size === 0 && this.subscriptionTimer) {
        clearInterval(this.subscriptionTimer);
        this.subscriptionTimer = null;
      }
      return { jsonrpc: "2.0", id, result: { unsubscribed: true, uri } };
    }
    if (method === "resources/read") {
      const uri = String(req.params?.uri ?? "");
      if (uri === "verdant://alerts") {
        const afterSeq = Number(req.params?.afterSeq ?? 0) || 0;
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: "application/json",
                text: JSON.stringify(
                  { seq: this.notificationSeq, alerts: this.getAlertsSince(afterSeq) },
                  null,
                  2
                )
              }
            ]
          }
        };
      }
      if (uri.startsWith("verdant://thread/")) {
        const threadId = uri.slice("verdant://thread/".length);
        const thread = this.readThread(threadId);
        if (!thread) {
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32002, message: `Thread resource not found: ${uri}` }
          };
        }
        const viewerPrismId = typeof req.params?.viewerPrismId === "string" && req.params.viewerPrismId.trim() ? req.params.viewerPrismId.trim() : this.subscriptionViewers.get(uri);
        if (viewerPrismId && !this.isThreadMember(thread, viewerPrismId)) {
          const reason2 = `refused: viewer ${viewerPrismId} is not a current member of ${uri}`;
          this.emitLogAlert("warning", "verdant.security", { uri, viewerPrismId, reason: reason2 });
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32003, message: reason2 }
          };
        }
        const allEvents = this.readThreadEvents(threadId);
        const latestSeq = allEvents.length;
        const retainedStartIdx = Math.max(0, latestSeq - this.maxRetainedThreadEvents);
        const oldestRetainedSeq = latestSeq === 0 ? 0 : retainedStartIdx + 1;
        const allWithSeq = allEvents.map((ev, idx) => ({
          ...ev,
          eventSeq: idx + 1
        }));
        const retained = allWithSeq.slice(retainedStartIdx);
        const preRetainedGovernance = allWithSeq.slice(0, retainedStartIdx).filter(isStewardGovernanceEvent);
        const governanceEvents = allWithSeq.filter(isStewardGovernanceEvent);
        const rawCursor = req.params?.afterSeq ?? req.params?.cursor;
        const parsedAfterSeq = typeof rawCursor === "number" ? rawCursor : typeof rawCursor === "string" && /^cur-.*-(\d+)$/.test(rawCursor) ? Number(rawCursor.replace(/^cur-.*-/, "")) : typeof rawCursor === "string" && /^\d+$/.test(rawCursor) ? Number(rawCursor) : 0;
        if (parsedAfterSeq > latestSeq) {
          const reason2 = `refused ERR_BAD_SEQUENCE: sequence ${parsedAfterSeq} is after the head ${latestSeq} of ${uri}`;
          this.emitLogAlert("warning", "verdant.security", {
            code: "ERR_BAD_SEQUENCE",
            uri,
            seen: parsedAfterSeq,
            head: latestSeq,
            reason: reason2
          });
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32602, message: reason2 }
          };
        }
        const gapDetected = parsedAfterSeq > 0 && oldestRetainedSeq > 1 && parsedAfterSeq < oldestRetainedSeq - 1;
        const events = parsedAfterSeq <= 0 || gapDetected ? [...preRetainedGovernance, ...retained] : retained.filter((ev) => ev.eventSeq > parsedAfterSeq);
        const cursor = `cur-${threadId}-${latestSeq}`;
        const execution = this.preSignStatus(threadId, void 0, viewerPrismId);
        const statusEtag = execution ? blake3Digest(canonicalJson({ latestSeq, execution })) : String(latestSeq);
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: "application/json",
                _meta: { sequence: latestSeq, etag: statusEtag },
                text: JSON.stringify(
                  {
                    seq: this.notificationSeq,
                    cursor,
                    latestSeq,
                    oldestRetainedSeq,
                    gapDetected,
                    snapshotRequired: gapDetected,
                    thread,
                    events,
                    ...execution ? { execution } : {},
                    governanceEvents
                  },
                  null,
                  2
                )
              }
            ]
          }
        };
      }
      if (uri.startsWith("verdant://capsule/")) {
        const kappa3 = uri.slice("verdant://capsule/".length).toLowerCase();
        const includeShards = req.params?.includeShards === true;
        try {
          const summary2 = await this.getStudioAdapter().handleCapsuleSummary(kappa3, includeShards);
          return {
            jsonrpc: "2.0",
            id,
            result: {
              contents: [
                {
                  uri,
                  mimeType: "application/json",
                  _meta: { sequence: 1, etag: "1" },
                  text: JSON.stringify(summary2, null, 2)
                }
              ]
            }
          };
        } catch (err) {
          return {
            jsonrpc: "2.0",
            id,
            error: {
              code: -32002,
              message: err instanceof Error ? err.message : `Capsule resource not found: ${uri}`
            }
          };
        }
      }
      if (uri.startsWith("verdant://mailbox/")) {
        const ipnsName = uri.slice("verdant://mailbox/".length);
        try {
          const verified = await this.readVerifiedMailboxResource(ipnsName);
          return {
            jsonrpc: "2.0",
            id,
            result: {
              contents: [
                {
                  uri,
                  mimeType: "application/json",
                  _meta: { sequence: verified.sequence, etag: String(verified.sequence) },
                  text: JSON.stringify(verified, null, 2)
                }
              ]
            }
          };
        } catch (err) {
          return {
            jsonrpc: "2.0",
            id,
            error: {
              code: -32002,
              message: err instanceof Error ? err.message : `Failed to verify mailbox ${uri}`
            }
          };
        }
      }
      if (uri === "verdant://identity-stream/github") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: "application/json",
                text: JSON.stringify(this.streamState?.doc ?? null, null, 2)
              }
            ]
          }
        };
      }
      if (uri === "verdant://custody/inventory") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: "application/json",
                text: JSON.stringify(this.getCustodyInventory(), null, 2)
              }
            ]
          }
        };
      }
      const reason = `refused ERR_UNKNOWN_RESOURCE: ${uri} is not a supported resource kind of verdant-mcp`;
      this.emitLogAlert("warning", "verdant.security", { code: "ERR_UNKNOWN_RESOURCE", uri, reason });
      return {
        jsonrpc: "2.0",
        id,
        error: { code: -32002, message: reason }
      };
    }
    return {
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Method not found: ${method}` }
    };
  }
};
function runStdioServer(runtime) {
  let buf = Buffer.alloc(0);
  let useContentLength = false;
  let queue = Promise.resolve();
  const writeResponse = (resp) => {
    const json = JSON.stringify(resp);
    if (useContentLength) {
      const bytes = Buffer.byteLength(json, "utf8");
      process.stdout.write(`Content-Length: ${bytes}\r
\r
${json}`);
    } else {
      process.stdout.write(`${json}
`);
    }
  };
  const unsubscribeNotifications = runtime.addNotificationListener((notif) => {
    writeResponse(notif);
  });
  const dispatchMessage = (rawJson) => {
    queue = queue.then(async () => {
      try {
        const parsed = JSON.parse(rawJson);
        const resp = await runtime.handleJsonRpc(parsed);
        if (resp) writeResponse(resp);
      } catch (err) {
        writeResponse({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: err instanceof Error ? err.message : "Parse error" }
        });
      }
    });
  };
  process.stdin.on("data", (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    while (buf.length > 0) {
      const head = buf.subarray(0, Math.min(32, buf.length)).toString("utf8");
      if (head.startsWith("Content-Length:")) {
        useContentLength = true;
        const sep = buf.indexOf("\r\n\r\n");
        if (sep === -1) return;
        const header = buf.subarray(0, sep).toString("utf8");
        const m = /Content-Length:\s*(\d+)/i.exec(header);
        if (!m) {
          buf = buf.subarray(sep + 4);
          continue;
        }
        const len = Number(m[1]);
        const bodyStart = sep + 4;
        if (buf.length < bodyStart + len) return;
        const body = buf.subarray(bodyStart, bodyStart + len).toString("utf8");
        buf = buf.subarray(bodyStart + len);
        void dispatchMessage(body);
      } else {
        const nl = buf.indexOf("\n");
        if (nl === -1) return;
        const line = buf.subarray(0, nl).toString("utf8").trim();
        buf = buf.subarray(nl + 1);
        if (line) dispatchMessage(line);
      }
    }
  });
  process.stdin.on("end", () => {
    unsubscribeNotifications();
    runtime.dispose();
    void queue.finally(() => process.exit(0));
  });
}
var isMain = isEntryModule(import.meta.url, "verdant-mcp-server", "verdant-mcp", /^runtime-[0-9a-f]{64}$/);
if (isMain) {
  const runtime = new VerdantMcpRuntime({
    cwd: process.env.VERDANT_CWD || process.cwd(),
    ...process.env.VERDANT_DATA_DIR ? { dataDir: process.env.VERDANT_DATA_DIR } : {},
    ...process.env.VERDANT_CUSTODY_DIR ? { custodyDir: process.env.VERDANT_CUSTODY_DIR } : {},
    subscriptionPollIntervalMs: Number(process.env.VERDANT_MCP_POLL_MS || "15000")
  });
  runStdioServer(runtime);
}
async function matchPreSignApproval(thread, grantProposal, approval, expected) {
  if (!approval || !grantProposal) return "missing";
  const data2 = grantProposal.data;
  if (grantProposal.threadId !== thread.id || grantProposal.id !== expected.grantProposalEventId || grantProposal.kind !== "proposal" || !data2 || typeof data2.operation !== "string" || typeof data2.title !== "string" || typeof data2.citation !== "string" || !data2.payload || typeof data2.payload !== "object" || Array.isArray(data2.payload) || canonicalJson(data2.payload) !== canonicalJson(expected.grantPayload)) return "mismatch";
  const digest = blake3Digest(canonicalJson({
    operation: data2.operation,
    title: data2.title,
    citation: data2.citation,
    payload: data2.payload
  }));
  if (digest !== data2.proposalDigest || digest !== expected.grantProposalDigest) return "mismatch";
  if (!/^blake3:[0-9a-f]{64}$/.test(expected.grantProposalDigest) || !expected.stewardKeyThumbprint || approval.threadId !== thread.id || approval.id !== expected.approvalEventId || approval.kind !== "approval" || approval.senderKind !== "human" || approval.senderPrismId !== expected.stewardPrismId || approval.data?.decision !== "grant" || approval.data?.proposalDigest !== expected.grantProposalDigest) return "mismatch";
  const verdict = await verifyStitchThreadEvent({
    event: approval,
    thread,
    pinnedKeys: /* @__PURE__ */ new Map([[expected.stewardPrismId, expected.stewardKeyThumbprint]])
  });
  return verdict.ok && verdict.keyThumbprint === expected.stewardKeyThumbprint ? "matched" : "mismatch";
}
async function classifyPreSignRecords(path, file, threadId, ranges) {
  const { Worker } = await import("node:worker_threads");
  const program = `import { open } from 'node:fs/promises';
import { parentPort, workerData } from 'node:worker_threads';
import { setImmediate as yieldTurn } from 'node:timers/promises';
const {path,file,threadId,ranges} = workerData;
const fd = await open(path,'r');
try {
  const stat = await fd.stat();
  if (String(stat.dev)+'/'+String(stat.ino) !== file) throw new Error('admitted log changed');
  const found = [];
  for (const [start,end] of ranges) {
    const buf = Buffer.allocUnsafe(end-start);
    for (let n=0;n<buf.length;) {
      const {bytesRead} = await fd.read(buf,n,Math.min(65536,buf.length-n),start+n);
      if (!bytesRead) throw new Error('incomplete admitted record');
      n+=bytesRead;
      if (n<buf.length) await yieldTurn();
    }
    const ev = JSON.parse(buf.toString('utf8'));
    if (ev.threadId === threadId && ev.kind === 'proposal' &&
        (ev.data?.operation === 'stage-bindings' || ev.data?.operation === 'prism-update')) {
      if (typeof ev.id !== 'string' || typeof ev.digest !== 'string') throw new Error('invalid admitted record');
      found.push({id:ev.id,digest:ev.digest,start,end});
    }
  }
  parentPort.postMessage(found);
} finally { await fd.close(); }`;
  return new Promise((resolve5, reject) => {
    const worker = new Worker(new URL("data:text/javascript," + encodeURIComponent(program)), {
      execArgv: [],
      workerData: { path, file, threadId, ranges }
    });
    worker.once("message", resolve5);
    worker.once("error", reject);
    worker.once("exit", () => reject(new Error("admitted-record worker exited before returning its page")));
  });
}
export {
  IDENTITY_STREAM_FILENAME,
  IDENTITY_STREAM_GIST_DESC,
  IDENTITY_STREAM_SPEC,
  NativeFileDirectRecipientClaimStore,
  NativeFileMailboxReservationStore,
  STITCH_RELAY_URL,
  VERDANT_MCP_TOOLS,
  VerdantMcpRuntime,
  createDualStitchRelayBridge,
  createOpenMailboxRelayBridge,
  matchPreSignApproval,
  verifyCandidateManifestAndMediaInventory
};
