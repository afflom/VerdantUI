import{createRequire as __vcr}from'node:module';const require=__vcr(import.meta.url);

// scripts/verdant-mcp-shim.ts
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

// src/generated/studio/history-envelope.mjs
var IV = new Uint32Array([1779033703, 3144134277, 1013904242, 2773480762, 1359893119, 2600822924, 528734635, 1541459225]);
var PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
var CHUNK_START = 1;
var CHUNK_END = 2;
var PARENT = 4;
var ROOT = 8;
function compress(cv, m, counter, len, flags) {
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
var words = (b, o) => {
  const w = new Uint32Array(16);
  for (let i = 0; i < 64 && o + i < b.length; i++) w[i >> 2] |= b[o + i] << 8 * (i & 3);
  return w;
};
function blake3(bytes) {
  const stack = [];
  const chunks = Math.max(1, Math.ceil(bytes.length / 1024));
  let out;
  for (let c = 0; c < chunks; c++) {
    const start = c * 1024, end = Math.min(start + 1024, bytes.length), blocks = Math.max(1, Math.ceil((end - start) / 64));
    let cv = IV;
    for (let b = 0; b < blocks; b++) {
      const o2 = start + b * 64, len = Math.min(64, end - o2);
      let flags = (b === 0 ? CHUNK_START : 0) | (b === blocks - 1 ? CHUNK_END : 0);
      if (c === chunks - 1 && b === blocks - 1 && stack.length === 0) flags |= ROOT;
      cv = compress(cv, words(bytes, o2), c, len, flags).slice(0, 8);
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
      cv = compress(IV, m, 0, 64, PARENT).slice(0, 8);
      total >>= 1;
    }
    stack.push(cv);
  }
  while (stack.length) {
    const left = stack.pop();
    const m = new Uint32Array(16);
    m.set(left);
    m.set(out, 8);
    out = compress(IV, m, 0, 64, PARENT | (stack.length === 0 ? ROOT : 0)).slice(0, 8);
  }
  const o = new Uint8Array(32);
  for (let i = 0; i < 32; i++) o[i] = out[i >> 2] >>> 8 * (i & 3) & 255;
  return Array.from(o, (x) => x.toString(16).padStart(2, "0")).join("");
}
var units = (a, b) => a < b ? -1 : a > b ? 1 : 0;
function jcs(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(jcs).join(",") + "]";
  return "{" + Object.keys(value).sort(units).map((k) => JSON.stringify(k) + ":" + jcs(value[k])).join(",") + "}";
}
var te = new TextEncoder();

// src/engine/verdantEnvelopeV2.ts
var teEnv = new TextEncoder();
function blake3JcsDigest(value) {
  return `blake3:${blake3(teEnv.encode(jcs(value)))}`;
}
var ENVELOPE_V2_SCHEMA = "verdant/envelope/2";
var HEX32_RE = /^[0-9a-f]{32}$/;
function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}
function generateReplayNonceHex() {
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  return bytesToHex(bytes);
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
      p256Hex: bytesToHex(sig),
      ...params.mlDsa65Hex ? { mlDsa65Hex: params.mlDsa65Hex } : {}
    },
    publicKeyJwk: identity.publicKeyJwk
  };
}

// src/engine/verdantOpenTransport.ts
var BASE32_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567";
var BASE32_LOOKUP = new Map(
  Array.from(BASE32_ALPHABET).map((ch, idx) => [ch, idx])
);
var MULTICODEC_RAW = 85;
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
var DELEGATED_PUT_RETRYABLE_STATUSES = /* @__PURE__ */ new Set([408, 425, 429, 502, 503, 504]);
var DELEGATED_PUT_DEFAULT_MAX_ATTEMPTS = 4;
var DELEGATED_PUT_DEFAULT_BASE_DELAY_MS = 350;
var DELEGATED_PUT_MAX_RETRY_AFTER_SECONDS = 15;
var DELEGATED_PUT_TYPE_ERROR_DEFAULT_MAX_ATTEMPTS = 2;
var DEFAULT_GATEWAY_429_COOLDOWN_MS = 6e4;
var MAX_GATEWAY_COOLDOWN_MS = 24 * 60 * 60 * 1e3;
var DEFAULT_OPAQUE_NETWORK_COOLDOWN_MS = 3e4;
var MAX_OPAQUE_NETWORK_COOLDOWN_MS = 3e5;
var TransportFailureError = class extends Error {
  constructor(message, detail) {
    super(message);
    this.name = "TransportFailureError";
    this.detail = detail;
  }
};
var gatewayCooldownUntilMs = /* @__PURE__ */ new Map();
var routeFailureCount = /* @__PURE__ */ new Map();
var scopePolicyDenials = /* @__PURE__ */ new Map();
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
  const sleepImpl = opts?.sleepImpl ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms)));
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
var textEncoder = new TextEncoder();
var MULTICODEC_LIBP2P_KEY = 114;
var MULTIHASH_IDENTITY = 0;
function pbVarintField(fieldNumber, value) {
  const tag = encodeVarint(fieldNumber << 3 | 0);
  const v = typeof value === "bigint" ? encodeBigVarint(value) : encodeVarint(value);
  return concatBytes([tag, v]);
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

// src/engine/prismIpnsRead.ts
var MAX_RECORD_BYTES = 10 * 1024;

// model/verdant-bootstrap.json
var verdant_bootstrap_default = {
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

// src/engine/verdantGatewayRegistry.ts
var RFC8032_TEST1_PUBLIC_KEY = new Uint8Array(
  "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a".match(/../g).map((h) => parseInt(h, 16))
);
function normalizeTransportRouteUrl(rawUrl) {
  return rawUrl.trim().replace(/\/+$/, "");
}
function parseModelTransportRoutes() {
  const rawList = verdant_bootstrap_default.transportRoutes;
  if (!Array.isArray(rawList)) return [];
  return rawList.filter((r) => Boolean(r && typeof r.url === "string" && r.url.trim()));
}
var MODEL_TRANSPORT_ROUTES = Object.freeze(parseModelTransportRoutes());
var DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL = (() => {
  const firstWriter = MODEL_TRANSPORT_ROUTES.find(
    (r) => r.kind === "delegated-routing" && r.operations.includes("ipns:write")
  );
  return normalizeTransportRouteUrl(firstWriter?.url ?? "");
})();
var DEFAULT_BOOTSTRAP_TRUSTLESS_GATEWAY_URL = (() => {
  const firstRead = MODEL_TRANSPORT_ROUTES.find((r) => r.kind === "trustless-gateway");
  return normalizeTransportRouteUrl(firstRead?.url ?? "");
})();
var DEFAULT_VERDANT_GATEWAYS = Object.freeze(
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

// src/generated/studio/history-identity.mjs
var te2 = new TextEncoder();
var unb64u = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
var N = BigInt("0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
var SALT = te2.encode("verdant/agent-key-derivation/1");
async function hk(ikm, info) {
  const k = await globalThis.crypto.subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  return new Uint8Array(await globalThis.crypto.subtle.deriveBits({ name: "HKDF", hash: "SHA-256", salt: SALT, info: te2.encode(info) }, k, 256));
}
var hexOf = (b) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
var PKCS8 = { X25519: "302e020100300506032b656e04220420", Ed25519: "302e020100300506032b657004220420" };
var pk8 = (prefix, d) => Uint8Array.from([...prefix.match(/../g).map((h) => parseInt(h, 16)), ...d]);
var P256_PKCS8 = "3041020100301306072a8648ce3d020106082a8648ce3d030107042730250201010420";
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

// src/generated/studio/push-engine.mjs
var enc = new TextEncoder();
var utf8 = (s) => enc.encode(s);
var concat = (...xs) => {
  const o = new Uint8Array(xs.reduce((n, x) => n + x.length, 0));
  let i = 0;
  for (const x of xs) {
    o.set(x, i);
    i += x.length;
  }
  return o;
};
var i2osp = (n, w) => {
  const o = new Uint8Array(w);
  for (let i = w - 1; i >= 0; i--) {
    o[i] = n & 255;
    n = Math.floor(n / 256);
  }
  return o;
};
var unhex = (s) => Uint8Array.from(s.match(/../g) || [], (x) => parseInt(x, 16));
var subtle = globalThis.crypto.subtle;
var PKCS8_X25519 = unhex("302e020100300506032b656e04220420");
var KEM = concat(utf8("KEM"), i2osp(32, 2));
var SUITE = concat(utf8("HPKE"), i2osp(32, 2), i2osp(1, 2), i2osp(3, 2));

// src/engine/verdantVerifiedMailboxHead.ts
var MAX_RECORD_BYTES2 = 10 * 1024;

// src/engine/verdantIpnsMailbox.ts
var DEFAULT_IPNS_ROUTING_URL = DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL;
var RELEASE_STEWARD_KEYS = Object.freeze([
  {
    role: "verdantui-release-steward",
    publicKeyXY: ["uBtD5UjZQyIbiVXBH0_qRVCDGnXhv6efSEo7okP67_I", "yuIYL0qt0WCuwx7hO7zzKva2WUM-thtxaj8Lmm0WWV4"]
  }
]);
var te3 = new TextEncoder();
var td = new TextDecoder();
var MemoryMailboxReservationStore = class {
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
var DEFAULT_BROWSER_MAILBOX_RESERVATION_STORE = new MemoryMailboxReservationStore("verdant:mbx:v1");

// src/engine/stitchKernelCustody.ts
var te4 = new TextEncoder();
var td2 = new TextDecoder();
var KERNEL_CHUNK_BYTES = 16 * 1024;
var KERNEL_SEND_HIGH_BYTES = 1024 * 1024;
var KERNEL_SEND_LOW_BYTES = 256 * 1024;
var STITCH_BUDGET_DEFAULTS = Object.freeze({
  requests: 4096,
  transferBytes: 16 * 1024 * 1024,
  storageBytes: 16 * 1024 * 1024,
  computeSteps: 1e6
});
function toHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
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
  const fp = (await sha256Hex(te4.encode(JSON.stringify({ x: publicKeyJwk.x, y: publicKeyJwk.y })))).slice(0, 8);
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

// src/engine/studioGeneratorCatalog.ts
var BLAKE3_IV = new Uint32Array([
  1779033703,
  3144134277,
  1013904242,
  2773480762,
  1359893119,
  2600822924,
  528734635,
  1541459225
]);
var BLAKE3_MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
var CHUNK_START2 = 1;
var CHUNK_END2 = 2;
var PARENT2 = 4;
var ROOT3 = 8;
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
function compress2(cv, blockWords, counter, blockLen, flags) {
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
function bytesToWords(block) {
  const words2 = new Uint32Array(16);
  const view = new DataView(block.buffer, block.byteOffset, block.byteLength);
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
    return compress2(BLAKE3_IV, words2, 0n, 64, PARENT2).subarray(0, 8);
  };
  let offset = 0;
  let lastChunkCv = new Uint32Array(BLAKE3_IV);
  let lastBlockWords = new Uint32Array(16);
  let lastBlockLen = 0;
  let lastFlags = CHUNK_START2 | CHUNK_END2;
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
      if (b === 0) flags |= CHUNK_START2;
      if (b === numBlocks - 1) flags |= CHUNK_END2;
      if (c === totalChunks - 1 && b === numBlocks - 1) {
        lastChunkCv = cv;
        lastBlockWords = words2;
        lastBlockLen = end - start;
        lastFlags = flags;
      } else {
        cv = new Uint32Array(compress2(cv, words2, chunkCounter, end - start, flags).subarray(0, 8));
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
    outWords = compress2(lastChunkCv, lastBlockWords, chunkCounter, lastBlockLen, lastFlags | ROOT3).subarray(0, 8);
  } else {
    let right = new Uint32Array(
      compress2(lastChunkCv, lastBlockWords, chunkCounter, lastBlockLen, lastFlags).subarray(0, 8)
    );
    while (cvStack.length > 1) {
      const left2 = cvStack.pop();
      right = new Uint32Array(parentCv(left2, right));
    }
    const left = cvStack.pop();
    const words2 = new Uint32Array(16);
    words2.set(left, 0);
    words2.set(right, 8);
    outWords = compress2(BLAKE3_IV, words2, 0n, 64, PARENT2 | ROOT3).subarray(0, 8);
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

// src/engine/verdantHelperOnboarding.ts
var HELPER_INVITE_SCHEMA = "verdant/helper-invite/1";
var HELPER_JOIN_REQUEST_SCHEMA = "verdant/helper-join-request/1";
var VALID_AGENT_SCOPES = /* @__PURE__ */ new Set([
  "chat",
  "propose-branch",
  "read-custody"
]);
var IPNS_NAME_RE = /^k51[a-z0-9]{40,80}$/;
var te5 = new TextEncoder();
function bytesToHex2(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
function hexToBytes(hex) {
  const clean = hex.trim();
  if (clean.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(clean)) {
    throw new Error("Invalid hex signature");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
function fromBase64Url(b64u) {
  const padded = b64u.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((b64u.length + 3) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}
function randomId(prefix) {
  const rand = new Uint8Array(8);
  globalThis.crypto.getRandomValues(rand);
  return `${prefix}-${bytesToHex2(rand)}`;
}
async function signDigestP256(privateKeyJwk, digest) {
  const subtle2 = globalThis.crypto?.subtle;
  if (!subtle2) throw new Error("WebCrypto SubtleCrypto unavailable");
  const key = await subtle2.importKey(
    "jwk",
    privateKeyJwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
  const sigBuf = await subtle2.sign(
    { name: "ECDSA", hash: "SHA-256" },
    key,
    te5.encode(digest)
  );
  return bytesToHex2(new Uint8Array(sigBuf));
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
    const sig = hexToBytes(signatureHex);
    const sigArr = new Uint8Array(sig.byteLength);
    sigArr.set(sig);
    return await subtle2.verify(
      { name: "ECDSA", hash: "SHA-256" },
      key,
      sigArr,
      te5.encode(digest)
    );
  } catch {
    return false;
  }
}
function normalizeScopes(scopes) {
  const cleaned = (scopes ?? []).filter((s) => VALID_AGENT_SCOPES.has(s));
  return cleaned.length > 0 ? [...new Set(cleaned)] : ["chat", "propose-branch"];
}
async function parseAndVerifyHelperInviteUrl(urlOrHash, nowMs = Date.now()) {
  const hashIdx = urlOrHash.indexOf("#");
  const rawHash = hashIdx >= 0 ? urlOrHash.slice(hashIdx + 1) : urlOrHash.replace(/^#/, "");
  const params = new URLSearchParams(rawHash);
  const encoded = params.get("helper-invite");
  if (!encoded) return { ok: false, reason: "missing helper-invite parameter" };
  let payload;
  try {
    payload = JSON.parse(fromBase64Url(encoded));
  } catch {
    return { ok: false, reason: "malformed helper-invite payload" };
  }
  const card = payload?.card;
  if (!card || card.schema !== HELPER_INVITE_SCHEMA) {
    return { ok: false, reason: "invalid helper-invite schema" };
  }
  if (!IPNS_NAME_RE.test(card.ownerIpnsMailbox) || !IPNS_NAME_RE.test(card.joinDropIpnsName)) {
    return { ok: false, reason: "invalid IPNS mailbox in helper invite" };
  }
  if (!payload.joinDropKey || payload.joinDropKey.ipnsName !== card.joinDropIpnsName) {
    return { ok: false, reason: "join drop key does not match signed invite mailbox" };
  }
  const expMs = Date.parse(card.expiresAt);
  if (!Number.isFinite(expMs) || expMs <= nowMs) {
    return { ok: false, reason: "helper invite has expired" };
  }
  const unsigned = {
    schema: card.schema,
    inviteId: card.inviteId,
    ownerPrismId: card.ownerPrismId,
    ownerIpnsMailbox: card.ownerIpnsMailbox,
    ownerPublicKeyJwk: card.ownerPublicKeyJwk,
    ...card.ownerHpkePublicKey ? { ownerHpkePublicKey: card.ownerHpkePublicKey } : {},
    label: card.label,
    scopes: card.scopes,
    releaseSourceUrl: card.releaseSourceUrl,
    ...card.expectedMcpSha256 ? { expectedMcpSha256: card.expectedMcpSha256 } : {},
    joinDropIpnsName: card.joinDropIpnsName,
    issuedAt: card.issuedAt,
    expiresAt: card.expiresAt
  };
  const expectedDigest = blake3Digest(canonicalJson(unsigned));
  if (expectedDigest !== card.digest) {
    return { ok: false, reason: "helper invite digest mismatch" };
  }
  const validSig = await verifyDigestP256(card.ownerPublicKeyJwk, card.digest, card.signatureHex);
  if (!validSig) {
    return { ok: false, reason: "helper invite owner signature invalid" };
  }
  return { ok: true, payload };
}
async function createSignedHelperJoinRequest(params) {
  if (!params.helperIdentity.privateKeyJwk) {
    throw new Error("Helper signing key unavailable");
  }
  if (!IPNS_NAME_RE.test(params.helperIpnsMailbox)) {
    throw new Error("Helper IPNS mailbox invalid");
  }
  const unsigned = {
    schema: HELPER_JOIN_REQUEST_SCHEMA,
    requestId: randomId("hreq"),
    inviteId: params.invite.inviteId,
    ownerPrismId: params.invite.ownerPrismId,
    helperPrismId: params.helperIdentity.prismId,
    helperIpnsMailbox: params.helperIpnsMailbox,
    helperPublicKeyJwk: params.helperIdentity.publicKeyJwk,
    helperHpkePublicKey: params.helperHpkePublicKey,
    label: params.label?.trim() || params.invite.label,
    scopes: normalizeScopes(params.invite.scopes),
    submittedAt: (/* @__PURE__ */ new Date()).toISOString()
  };
  const digest = blake3Digest(canonicalJson(unsigned));
  const signatureHex = await signDigestP256(params.helperIdentity.privateKeyJwk, digest);
  return { ...unsigned, digest, signatureHex };
}

// scripts/verdant-mcp-release.ts
var MCP_BUNDLE_PATH = "mcp/verdant-mcp.mjs";
var MCP_GRANT_PATH = "mcp/release-grant.json";
function parseReleaseDigest(digest) {
  const m = /^verdantui-v([0-9A-Za-z.+-]+?)@([0-9a-f]{40})(?:\+mcp\.sha256-([0-9a-f]{64}))?$/.exec(digest);
  return m ? { version: m[1], commit: m[2], mcpSha256: m[3] ?? null } : null;
}
async function sha256Hex2(bytes) {
  const d = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}
var te6 = new TextEncoder();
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
  const digest = `blake3:${blake3(te6.encode(jcs(unsigned)))}`;
  if (ev.digest !== digest) return { ok: false, reason: "digest mismatch" };
  if (ev.id !== `evt-${digest.slice(7, 19)}`) return { ok: false, reason: "id mismatch" };
  const hex = ev.signatureHex ?? "";
  if (!/^[0-9a-f]{128}$/i.test(hex)) return { ok: false, reason: "malformed signature" };
  const sig = new Uint8Array(hex.match(/../g).map((h) => parseInt(h, 16)));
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
    te6.encode(jcs({ ...unsigned, digest: ev.digest }))
  );
  return valid ? { ok: true } : { ok: false, reason: "invalid signature" };
}

// scripts/verdant-mcp-shim.ts
var DEFAULT_RELEASE_SOURCES = ["https://afflom.github.io/VerdantUI/"];
function log(msg) {
  process.stderr.write(`verdant-mcp-shim: ${msg}
`);
}
function ownerKeysFromEnv() {
  const raw = process.env.VERDANT_OWNER_KEYS;
  if (raw) return JSON.parse(raw);
  return RELEASE_STEWARD_KEYS.map((k) => ({ role: k.role, publicKeyXY: k.publicKeyXY }));
}
function semverGt(a, b) {
  const pa = a.split(/[.+-]/).map((n) => Number.parseInt(n, 10) || 0);
  const pb = b.split(/[.+-]/).map((n) => Number.parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i++) if (pa[i] !== pb[i]) return pa[i] > pb[i];
  return false;
}
async function resolveRelease(opts) {
  const f = opts.fetchImpl ?? fetch;
  const refusals = [];
  let best = null;
  for (const src of opts.sources) {
    try {
      const base = src.endsWith("/") ? src : `${src}/`;
      const bust = `?t=${Date.now()}`;
      const lb = await (await f(new URL(`live-bundle.json${bust}`, base))).json();
      const grant = await (await f(new URL(`${MCP_GRANT_PATH}${bust}`, base))).json();
      const digest = String(grant?.data?.proposalDigest ?? "");
      const parsed = parseReleaseDigest(digest);
      if (!parsed || !parsed.mcpSha256) throw new Error(`grant names no MCP runtime (${digest})`);
      if (parsed.version !== lb.version || parsed.mcpSha256 !== lb.mcp?.sha256) {
        throw new Error("live-bundle does not match the grant");
      }
      const verdict = await verifyOwnerGrant(grant, opts.owners, digest);
      if (!verdict.ok) throw new Error(verdict.reason);
      if (best && !semverGt(parsed.version, best.version)) continue;
      const path = join(opts.home, `runtime-${parsed.mcpSha256}.mjs`);
      if (!existsSync(path)) {
        const bytes = new Uint8Array(await (await f(new URL(MCP_BUNDLE_PATH, base))).arrayBuffer());
        if (await sha256Hex2(bytes) !== parsed.mcpSha256) throw new Error("runtime bytes do not match the grant");
        writeFileSync(`${path}.part`, bytes);
        renameSync(`${path}.part`, path);
      }
      best = { version: parsed.version, digest, sha256: parsed.mcpSha256, path };
    } catch (err) {
      refusals.push(`${src}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  return { runtime: best, refusals };
}
var McpSessionProxy = class {
  constructor(write, env, cwd) {
    this.write = write;
    this.env = env;
    this.cwd = cwd;
    this.child = null;
    this.initRequest = null;
    this.initialized = false;
    this.subscriptions = /* @__PURE__ */ new Map();
    this.inflight = /* @__PURE__ */ new Map();
    /** Client messages that arrive while a swap is replaying state; they go to the new runtime. */
    this.held = null;
    this.pendingSwap = null;
    this.replayWaiters = /* @__PURE__ */ new Map();
    this.current = null;
  }
  fromClient(msg) {
    if (msg.method === "initialize") this.initRequest = msg;
    if (msg.method === "notifications/initialized") this.initialized = true;
    if (msg.method === "resources/subscribe") {
      const uri = String(msg.params?.uri ?? "");
      if (uri) this.subscriptions.set(uri, msg);
    }
    if (msg.method === "resources/unsubscribe") {
      this.subscriptions.delete(String(msg.params?.uri ?? ""));
    }
    if (msg.id !== void 0 && typeof msg.method === "string") this.inflight.set(String(msg.id), msg);
    if (this.held) this.held.push(msg);
    else this.child?.stdin.write(`${JSON.stringify(msg)}
`);
  }
  fromChild(child, msg) {
    if (child !== this.child) return;
    if (msg.id !== void 0 && msg.method === void 0) {
      this.inflight.delete(String(msg.id));
      const result = msg.result;
      if (this.initRequest && msg.id === this.initRequest.id && result?.capabilities) {
        const caps = result.capabilities;
        caps.tools = { ...caps.tools ?? {}, listChanged: true };
      }
    }
    this.write(JSON.stringify(msg));
    if (this.pendingSwap && this.inflight.size === 0) void this.swapTo(this.pendingSwap);
  }
  launch(rt) {
    const child = spawn(process.execPath, [rt.path], { cwd: this.cwd, env: this.env, stdio: ["pipe", "pipe", "inherit"] });
    const rl = createInterface({ input: child.stdout });
    rl.on("line", (line) => {
      if (!line.trim()) return;
      try {
        const msg = JSON.parse(line);
        const waiter = msg.method === void 0 ? this.replayWaiters.get(String(msg.id)) : void 0;
        if (waiter) {
          this.replayWaiters.delete(String(msg.id));
          waiter(msg);
          return;
        }
        this.fromChild(child, msg);
      } catch {
      }
    });
    child.on("exit", (code) => {
      if (child === this.child && this.current) {
        log(`runtime ${this.current.version} exited (${code}); restarting it`);
        void this.swapTo(this.current, true);
      }
    });
    return child;
  }
  /** Sends one request to `child` and resolves with its response, which the client never sees. */
  replay(child, msg) {
    return new Promise((resolve) => {
      const id = String(msg.id);
      const timer = setTimeout(() => {
        this.replayWaiters.delete(id);
        resolve(null);
      }, 3e4);
      this.replayWaiters.set(id, (j) => {
        clearTimeout(timer);
        resolve(j);
      });
      child.stdin.write(`${JSON.stringify(msg)}
`);
    });
  }
  async start(rt) {
    this.current = rt;
    this.child = this.launch(rt);
  }
  /** Moves the session to `rt` between requests; the client keeps its session. */
  async swapTo(rt, restart = false) {
    if (!restart && this.inflight.size > 0) {
      this.pendingSwap = rt;
      return;
    }
    this.pendingSwap = null;
    const old = this.child;
    this.held = restart ? [...this.inflight.values()] : [];
    const next = this.launch(rt);
    if (this.initRequest) {
      await this.replay(next, { ...this.initRequest, id: "verdant-shim-init" });
      if (this.initialized) next.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" })}
`);
      let n = 0;
      for (const sub of this.subscriptions.values()) {
        await this.replay(next, { ...sub, id: `verdant-shim-sub-${n++}` });
      }
    }
    this.current = rt;
    this.child = next;
    const held = this.held;
    this.held = null;
    for (const m of held) next.stdin.write(`${JSON.stringify(m)}
`);
    if (old && old !== next) {
      old.removeAllListeners("exit");
      old.kill();
    }
    if (!restart && this.initialized) {
      this.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/tools/list_changed" }));
      this.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/resources/list_changed" }));
    }
    log(`${restart ? "restarted" : "moved to"} ${rt.version} (${rt.sha256.slice(0, 12)}\u2026)`);
  }
};
async function joinHelperFromInviteUrl(opts) {
  const parsed = await parseAndVerifyHelperInviteUrl(opts.inviteUrl);
  if (!parsed.ok) {
    throw new Error(`refused helper invite: ${parsed.reason}`);
  }
  const { card, joinDropKey } = parsed.payload;
  const ownerX = card.ownerPublicKeyJwk.x;
  const ownerY = card.ownerPublicKeyJwk.y;
  if (!ownerX || !ownerY) {
    throw new Error("refused helper invite: missing owner P-256 public key");
  }
  mkdirSync(opts.home, { recursive: true });
  mkdirSync(opts.dataDir, { recursive: true });
  const ownerKeys = [
    { role: card.ownerPrismId, publicKeyXY: [ownerX, ownerY] },
    ...RELEASE_STEWARD_KEYS.map((k) => ({ role: k.role, publicKeyXY: k.publicKeyXY }))
  ];
  const { runtime, refusals } = await resolveRelease({
    sources: [card.releaseSourceUrl],
    owners: ownerKeys,
    home: opts.home,
    fetchImpl: opts.fetchImpl
  });
  if (!runtime) {
    throw new Error(`refused MCP runtime pull (${refusals.join("; ")})`);
  }
  if (card.expectedMcpSha256 && runtime.sha256 !== card.expectedMcpSha256) {
    throw new Error(
      `refused MCP runtime sha256 mismatch: expected ${card.expectedMcpSha256}, got ${runtime.sha256}`
    );
  }
  writeFileSync(join(opts.home, "current.json"), `${JSON.stringify(runtime, null, 2)}
`);
  const slug = card.label.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 20) || "helper";
  const helperIdentity = await createPrismIdentity({ slug, carrier: "local" });
  const mailboxKp = await createEd25519IpnsKeypair();
  if (!helperIdentity.privateKeyJwk) {
    throw new Error("helper identity missing privateKeyJwk");
  }
  const derivedKeys = await deriveKeys({
    privateKeyJwk: helperIdentity.privateKeyJwk
  });
  const hpkePubJwk = {
    kty: derivedKeys.hpke.kty,
    crv: derivedKeys.hpke.crv,
    x: derivedKeys.hpke.x,
    ext: derivedKeys.hpke.ext
  };
  const hpkePrivJwk = derivedKeys.hpke;
  const helperHpkePublicKey = String(hpkePubJwk.x ?? "");
  writeFileSync(join(opts.dataDir, "identity.json"), `${JSON.stringify(helperIdentity, null, 2)}
`, { mode: 384 });
  writeFileSync(
    join(opts.dataDir, "ipns-mailbox-key.json"),
    `${JSON.stringify(
      {
        schema: "verdant/ipns-mailbox-key/1",
        ipnsName: mailboxKp.ipnsName,
        publicKeyJwk: mailboxKp.publicKeyJwk,
        privateKeyJwk: mailboxKp.privateKeyJwk
      },
      null,
      2
    )}
`,
    { mode: 384 }
  );
  writeFileSync(
    join(opts.dataDir, "hpke-key.json"),
    `${JSON.stringify({ publicKeyJwk: hpkePubJwk, privateKeyJwk: hpkePrivJwk }, null, 2)}
`,
    { mode: 384 }
  );
  const peersPath = join(opts.dataDir, "ipns-peers.json");
  const existingPeers = existsSync(peersPath) ? JSON.parse(readFileSync(peersPath, "utf8")) : [];
  const nextPeers = Array.from(/* @__PURE__ */ new Set([...existingPeers, card.ownerIpnsMailbox]));
  writeFileSync(peersPath, `${JSON.stringify(nextPeers, null, 2)}
`);
  const joinRequest = await createSignedHelperJoinRequest({
    invite: card,
    helperIdentity,
    helperIpnsMailbox: mailboxKp.ipnsName,
    helperHpkePublicKey,
    label: card.label
  });
  writeFileSync(
    join(opts.dataDir, "pending-helper-join.json"),
    `${JSON.stringify(
      {
        inviteId: card.inviteId,
        ownerPrismId: card.ownerPrismId,
        ownerIpnsMailbox: card.ownerIpnsMailbox,
        ownerPublicKeyJwk: card.ownerPublicKeyJwk,
        helperPrismId: helperIdentity.prismId,
        helperIpnsMailbox: mailboxKp.ipnsName,
        requestId: joinRequest.requestId,
        submittedAt: joinRequest.submittedAt
      },
      null,
      2
    )}
`
  );
  const envelope = await createSignedEnvelopeV2(helperIdentity, {
    deliveryClass: "persistent",
    payloadKind: "catalog-pin",
    destinationKeyId: card.ownerPrismId,
    payload: {
      ipnsMailbox: mailboxKp.ipnsName,
      relayPayload: {
        type: HELPER_JOIN_REQUEST_SCHEMA,
        helperJoinRequest: joinRequest
      }
    }
  });
  const envBytes = new TextEncoder().encode(JSON.stringify(envelope));
  const idCid = encodeIdentityCidV1(envBytes);
  const recBytes = await createSignedIpnsV2Record({
    privateKeyJwk: joinDropKey.privateKeyJwk,
    value: `/ipfs/${idCid}`,
    sequence: 1n,
    validityMs: 24 * 60 * 60 * 1e3
  });
  const routingUrl = (opts.routingUrl ?? DEFAULT_IPNS_ROUTING_URL).replace(/\/+$/, "");
  await publishIpnsRecordDelegated(
    routingUrl,
    joinDropKey.ipnsName,
    recBytes,
    opts.fetchImpl
  );
  return {
    runtime,
    helperPrismId: helperIdentity.prismId,
    helperIpnsMailbox: mailboxKp.ipnsName,
    joinRequest
  };
}
async function main() {
  const home = process.env.VERDANT_SHIM_HOME || join(homedir(), ".verdant-mcp");
  mkdirSync(home, { recursive: true });
  const joinIdx = process.argv.indexOf("--join");
  if (joinIdx >= 0) {
    const inviteUrl = process.argv[joinIdx + 1];
    if (!inviteUrl) {
      log('usage: verdant-mcp-shim --join "<helper-invite-url>"');
      process.exit(1);
    }
    const runtimeCwd2 = process.env.VERDANT_CWD || process.cwd();
    const dataDir = join(runtimeCwd2, ".verdant", "mcp");
    const joined = await joinHelperFromInviteUrl({ inviteUrl, home, dataDir });
    process.stdout.write(
      `${JSON.stringify(
        {
          status: "awaiting-owner-approval",
          helperPrismId: joined.helperPrismId,
          helperIpnsMailbox: joined.helperIpnsMailbox,
          inviteId: joined.joinRequest.inviteId,
          requestId: joined.joinRequest.requestId,
          mcpRuntimeVersion: joined.runtime.version,
          mcpRuntimeSha256: joined.runtime.sha256
        },
        null,
        2
      )}
`
    );
    return;
  }
  const sources = (process.env.VERDANT_RELEASE_SOURCES || DEFAULT_RELEASE_SOURCES.join(",")).split(",").map((s) => s.trim()).filter(Boolean);
  const owners = ownerKeysFromEnv();
  const currentPath = join(home, "current.json");
  let current = existsSync(currentPath) ? JSON.parse(readFileSync(currentPath, "utf8")) : null;
  if (current && !existsSync(current.path)) current = null;
  const check = async () => {
    const { runtime, refusals } = await resolveRelease({ sources, owners, home });
    for (const r of refusals) log(`refused ${r}`);
    if (runtime && (!current || semverGt(runtime.version, current.version))) {
      writeFileSync(currentPath, `${JSON.stringify(runtime, null, 2)}
`);
      return runtime;
    }
    return null;
  };
  if (!current) current = await check();
  if (!current) {
    log("no owner-granted MCP runtime is reachable from any release source");
    process.exit(1);
  }
  const runtimeCwd = process.env.VERDANT_CWD || process.cwd();
  const proxy = new McpSessionProxy((line) => process.stdout.write(`${line}
`), process.env, runtimeCwd);
  await proxy.start(current);
  const rl = createInterface({ input: process.stdin });
  rl.on("line", (line) => {
    if (!line.trim()) return;
    try {
      proxy.fromClient(JSON.parse(line));
    } catch {
    }
  });
  rl.on("close", () => process.exit(0));
  const every = Number(process.env.VERDANT_UPDATE_MS || "600000");
  setInterval(() => {
    void check().then((next) => {
      if (next) {
        current = next;
        void proxy.swapTo(next);
      }
    });
  }, every).unref();
}
if (process.argv[1] && /verdant-mcp-shim(\.ts|\.mjs)?$/.test(process.argv[1])) {
  void main();
}
export {
  DEFAULT_RELEASE_SOURCES,
  McpSessionProxy,
  joinHelperFromInviteUrl,
  ownerKeysFromEnv,
  resolveRelease
};
