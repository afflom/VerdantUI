/**
 * Durable Root Prism Identity Custody Adapter (`src/engine/verdantRootIdentity.ts`)
 *
 * Thin host glue over Studio's verified `src/generated/studio/history-identity.mjs`
 * (`Studio.Mailbox.History`, commit `347b245c…`, 630/630 LexLean theorems):
 *   - Single root identity persisted in IndexedDB custody (`verdant/root-identity/1`),
 *     never split across `localStorage` keys.
 *   - Automatically migrates legacy `localStorage` identity + IPNS mailbox records into
 *     the single IndexedDB root record, verifying `chainSigner` from the held mailbox chain
 *     so split-brain `prism:device-*` records are linked rather than replacing the primary ID.
 *   - Fail-closed: if the root record is missing/corrupt while mailbox or threads exist, or
 *     if transport keys linger in another storage layer, refuses with Studio's typed `Refusal`
 *     (`ERR_ROOT_IDENTITY_UNAVAILABLE` / `ERR_SPLIT_KEY_STORAGE`) and NEVER silently mints
 *     a replacement `prism:device-*` identity.
 */

import { DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL, ipnsHeadReadUrl } from './verdantGatewayRegistry';
import {
  bootIdentity,
  deriveKeys,
  LEGACY,
  loadIdentity,
  Refusal,
  ROOT,
  threadVisible,
} from '../generated/studio/history-identity.mjs';
import { verifyEnvelope } from '../generated/studio/history-envelope.mjs';
import { unb64u } from '../generated/studio/push-engine.mjs';
import type { PrismInstanceIdentity } from './stitchKernelCustody';
import {
  deriveEd25519IpnsName,
  verifyAndDecodeIpnsV2Record,
  type Ed25519IpnsKeypair,
} from './verdantOpenTransport';

export { LEGACY, Refusal, ROOT, bootIdentity, deriveKeys, loadIdentity, threadVisible };

export interface RootCustodyStore {
  get(key: string): Promise<RootIdentityRecord | null>;
  put(key: string, value: RootIdentityRecord): Promise<void>;
  delete?(key: string): Promise<void>;
}

export interface LegacyStorageLike {
  getItem(key: string): string | null;
  setItem?(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface BoundMailboxKeys {
  readonly ipns?: Ed25519IpnsKeypair;
  readonly ipnsSequence?: number;
  readonly ipnsLastEnvelopeJson?: string;
  readonly ipnsLastEnvelopeId?: string;
  readonly ipnsLastEnvelopeDigest?: string;
  readonly [key: string]: unknown;
}

export interface RootIdentityRecord {
  readonly schema: typeof ROOT;
  readonly prismId: string;
  readonly privateKeyJwk: JsonWebKey;
  readonly linked: readonly string[];
  readonly boundKeys: BoundMailboxKeys;
  readonly createdAt?: string;
  readonly serviceInstanceId?: string;
}

export interface BootedRootIdentity {
  readonly prismId: string;
  readonly linked: readonly string[];
  readonly keys: {
    readonly vapid: JsonWebKey;
    readonly hpke: JsonWebKey;
    readonly ipns: JsonWebKey | Ed25519IpnsKeypair;
    readonly ipnsSequence?: number;
    readonly ipnsLastEnvelopeJson?: string;
    readonly ipnsLastEnvelopeId?: string;
    readonly ipnsLastEnvelopeDigest?: string;
  };
  readonly bound: readonly string[];
  readonly persisted: boolean;
  readonly boot: 'loaded' | 'migrated' | 'minted';
  /** Compatibility `PrismInstanceIdentity` view backed directly by the single root P-256 key. */
  readonly instanceIdentity: PrismInstanceIdentity;
  /** Resolved Ed25519 IPNS mailbox keypair (either bound legacy keypair or HKDF-derived from root). */
  readonly mailboxKeypair: Ed25519IpnsKeypair;
  readonly mailboxSequence: number;
  readonly mailboxLastEnvelopeJson?: string;
  readonly mailboxLastEnvelopeId?: string;
  readonly mailboxLastEnvelopeDigest?: string;
}

const IDB_NAME = 'verdant-root-custody-v1';
const IDB_STORE = 'records';
const IDB_VERSION = 1;

const memoryCustodyMap = new Map<string, RootIdentityRecord>();

function createMemoryCustody(): RootCustodyStore {
  return {
    async get(key) {
      const v = memoryCustodyMap.get(key);
      return v ? (JSON.parse(JSON.stringify(v)) as RootIdentityRecord) : null;
    },
    async put(key, value) {
      memoryCustodyMap.set(key, JSON.parse(JSON.stringify(value)) as RootIdentityRecord);
    },
    async delete(key) {
      memoryCustodyMap.delete(key);
    },
  };
}

let cachedCustodyStore: RootCustodyStore | null = null;

export const DEFAULT_CUSTODY_IDB_TIMEOUT_MS = 3_000;

const NON_FATAL_CUSTODY_STORAGE_ERROR_NAMES = new Set([
  'QuotaExceededError',
  'AbortError',
  'UnknownError',
  'InvalidStateError',
  'TransactionInactiveError',
]);

const NON_FATAL_CUSTODY_STORAGE_MESSAGE_RE =
  /QuotaExceededError|IndexedDB (?:get|put|delete|open) (?:aborted|failed|blocked|timed out)/i;

/**
 * Returns true when an error from IndexedDB custody is a recoverable browser storage error
 * (e.g., QuotaExceededError or transaction abort) rather than a cryptographic/monotonicity `Refusal`.
 */
export function isNonFatalCustodyStorageError(err: unknown): boolean {
  if (err instanceof Refusal || err == null) return false;
  if (typeof err !== 'object' && typeof err !== 'string') return false;
  const name =
    typeof err === 'object' && typeof (err as { name?: unknown }).name === 'string'
      ? (err as { name: string }).name
      : '';
  if (NON_FATAL_CUSTODY_STORAGE_ERROR_NAMES.has(name)) {
    return true;
  }
  const message =
    err instanceof Error
      ? err.message
      : typeof err === 'object' && typeof (err as { message?: unknown }).message === 'string'
        ? (err as { message: string }).message
        : typeof err === 'string'
          ? err
          : '';
  return NON_FATAL_CUSTODY_STORAGE_MESSAGE_RE.test(message);
}

export function openRootIdentityCustody(
  timeoutMs = DEFAULT_CUSTODY_IDB_TIMEOUT_MS,
): RootCustodyStore {
  const useCache = timeoutMs === DEFAULT_CUSTODY_IDB_TIMEOUT_MS;
  if (useCache && cachedCustodyStore) return cachedCustodyStore;
  if (typeof indexedDB === 'undefined') {
    const mem = createMemoryCustody();
    if (useCache) cachedCustodyStore = mem;
    return mem;
  }

  const safeTimeoutMs = Math.max(1, timeoutMs);
  const openDb = (): Promise<IDBDatabase> =>
    new Promise((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        reject(new Error('IndexedDB open timed out'));
      }, safeTimeoutMs);
      const req = indexedDB.open(IDB_NAME, IDB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => {
        if (settled) {
          try {
            req.result.close();
          } catch {
            // Ignore late open close
          }
          return;
        }
        settled = true;
        clearTimeout(timer);
        resolve(req.result);
      };
      req.onerror = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(req.error ?? new Error('IndexedDB open failed'));
      };
      req.onblocked = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(new Error('IndexedDB open blocked'));
      };
    });

  const store: RootCustodyStore = {
    async get(key) {
      const db = await openDb();
      return new Promise<RootIdentityRecord | null>((resolve, reject) => {
        let settled = false;
        let resultValue: RootIdentityRecord | null = null;
        let timer: ReturnType<typeof setTimeout> | null = null;
        const finishResolve = () => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          resolve(resultValue);
        };
        const finishReject = (err: unknown) => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          reject(err);
        };
        const tx = db.transaction(IDB_STORE, 'readonly');
        timer = setTimeout(() => {
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          finishReject(new Error('IndexedDB get timed out'));
        }, safeTimeoutMs);
        const req = tx.objectStore(IDB_STORE).get(key);
        req.onsuccess = () => {
          resultValue = (req.result as RootIdentityRecord | undefined) ?? null;
        };
        req.onerror = () => finishReject(req.error ?? new Error('IndexedDB get failed'));
        tx.onerror = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB get failed'));
        tx.onabort = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB get aborted'));
        tx.oncomplete = finishResolve;
      });
    },
    async put(key, value) {
      const db = await openDb();
      return new Promise<void>((resolve, reject) => {
        let settled = false;
        let timer: ReturnType<typeof setTimeout> | null = null;
        const finishResolve = () => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          resolve();
        };
        const finishReject = (err: unknown) => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          reject(err);
        };
        const tx = db.transaction(IDB_STORE, 'readwrite');
        timer = setTimeout(() => {
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          finishReject(new Error('IndexedDB put timed out'));
        }, safeTimeoutMs);
        const req = tx.objectStore(IDB_STORE).put(value, key);
        req.onerror = () => finishReject(req.error ?? new Error('IndexedDB put failed'));
        tx.oncomplete = finishResolve;
        tx.onerror = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB put failed'));
        tx.onabort = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB put aborted'));
      });
    },
    async delete(key) {
      const db = await openDb();
      return new Promise<void>((resolve, reject) => {
        let settled = false;
        let timer: ReturnType<typeof setTimeout> | null = null;
        const finishResolve = () => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          resolve();
        };
        const finishReject = (err: unknown) => {
          if (settled) return;
          settled = true;
          if (timer !== null) clearTimeout(timer);
          try {
            db.close();
          } catch {
            // Ignore close error
          }
          reject(err);
        };
        const tx = db.transaction(IDB_STORE, 'readwrite');
        timer = setTimeout(() => {
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          finishReject(new Error('IndexedDB delete timed out'));
        }, safeTimeoutMs);
        const req = tx.objectStore(IDB_STORE).delete(key);
        req.onerror = () => finishReject(req.error ?? new Error('IndexedDB delete failed'));
        tx.oncomplete = finishResolve;
        tx.onerror = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB delete failed'));
        tx.onabort = () => finishReject(tx.error ?? req.error ?? new Error('IndexedDB delete aborted'));
      });
    },
  };
  if (useCache) cachedCustodyStore = store;
  return store;
}

function getDefaultLegacyStorage(): LegacyStorageLike {
  if (typeof localStorage !== 'undefined') {
    return {
      getItem: (k) => {
        try {
          return localStorage.getItem(k);
        } catch {
          return null;
        }
      },
      setItem: (k, v) => {
        try {
          localStorage.setItem(k, v);
        } catch {
          // Ignore quota
        }
      },
      removeItem: (k) => {
        try {
          localStorage.removeItem(k);
        } catch {
          // Ignore storage error
        }
      },
    };
  }
  return {
    getItem: () => null,
    removeItem: () => {},
  };
}

function isEd25519IpnsKeypair(v: unknown): v is Ed25519IpnsKeypair {
  return (
    Boolean(v) &&
    typeof v === 'object' &&
    typeof (v as Ed25519IpnsKeypair).ipnsName === 'string' &&
    (v as Ed25519IpnsKeypair).ipnsName.startsWith('k51') &&
    Boolean((v as Ed25519IpnsKeypair).privateKeyJwk)
  );
}

/**
 * Converts a Studio HKDF-derived Ed25519 JWK (`deriveKeys().ipns`) into a canonical
 * `Ed25519IpnsKeypair` with its deterministic `k51…` CIDv1 IPNS name.
 */
export function ed25519JwkToIpnsKeypair(jwk: JsonWebKey): Ed25519IpnsKeypair {
  if (!jwk || jwk.kty !== 'OKP' || jwk.crv !== 'Ed25519' || typeof jwk.x !== 'string' || typeof jwk.d !== 'string') {
    throw new Refusal('ERR_ROOT_IDENTITY_UNAVAILABLE', 'derived Ed25519 mailbox key is invalid');
  }
  const rawPub = unb64u(jwk.x);
  const ipnsName = deriveEd25519IpnsName(rawPub);
  const publicKeyJwk: JsonWebKey = { kty: 'OKP', crv: 'Ed25519', x: jwk.x, ext: true };
  return {
    schema: 'verdant/ipns-ed25519-key/1',
    ipnsName,
    publicKeyJwk,
    privateKeyJwk: { ...jwk },
  };
}

function parseJsonSafe(raw: string | null): unknown {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function detectThreadsHeld(legacy: LegacyStorageLike): boolean {
  const hist = parseJsonSafe(legacy.getItem(LEGACY.history)) as {
    localThreads?: Array<{ id?: string }>;
    localEvents?: Record<string, unknown[]>;
  } | null;
  if (hist && Array.isArray(hist.localThreads)) {
    const hasNonDefaultThread = hist.localThreads.some((t) => t?.id && t.id !== 'local-notes-self');
    if (hasNonDefaultThread) return true;
    const selfEvents = hist.localEvents?.['local-notes-self'];
    if (Array.isArray(selfEvents) && selfEvents.length > 1) return true;
  }
  const streamCfg = parseJsonSafe(legacy.getItem('verdant_identity_stream_config_v1')) as {
    syncTopic?: string;
  } | null;
  if (streamCfg && typeof streamCfg.syncTopic === 'string' && streamCfg.syncTopic.trim().length > 0) {
    return true;
  }
  return false;
}

/**
 * Discovers the cryptographically verified `chainSigner` from a legacy held IPNS mailbox
 * (`lastEnvelopeJson` locally, or optionally its live IPNS V2 head record on Delegated Routing)
 * so migration from split legacy `localStorage` records picks the true canonical Prism ID.
 */
async function discoverLegacyChainSigner(
  legacy: LegacyStorageLike,
  opts?: { readonly routingUrl?: string; readonly fetchImpl?: typeof fetch },
): Promise<string | null> {
  const mailbox = parseJsonSafe(legacy.getItem(LEGACY.mailbox)) as {
    keypair?: { ipnsName?: string };
    lastEnvelopeJson?: string;
  } | null;
  if (!mailbox) return null;

  // 1. Offline-first: verify persisted `lastEnvelopeJson` with Studio's `verifyEnvelope`
  if (typeof mailbox.lastEnvelopeJson === 'string' && mailbox.lastEnvelopeJson.trim()) {
    try {
      const v = await verifyEnvelope(new TextEncoder().encode(mailbox.lastEnvelopeJson));
      if (v.signatureOk && typeof v.envelope?.senderPrismId === 'string') {
        return v.envelope.senderPrismId;
      }
    } catch {
      // Fall through to optional live mailbox head check
    }
  }

  // 2. Live check of our own held `k51…` mailbox head if online
  const ipnsName = mailbox.keypair?.ipnsName;
  if (typeof ipnsName === 'string' && ipnsName.startsWith('k51')) {
    const fetchFn = opts?.fetchImpl ?? (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    if (fetchFn) {
      try {
        const base = (opts?.routingUrl || DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL).replace(/\/+$/, '');
        const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
        const timer = controller ? setTimeout(() => controller.abort(), 3_500) : null;
        try {
          const res = await fetchFn(ipnsHeadReadUrl(base, ipnsName), {
            headers: { Accept: 'application/vnd.ipfs.ipns-record' },
            cache: 'no-store',
            ...(controller ? { signal: controller.signal } : {}),
          });
          if (res.ok) {
            const dec = await verifyAndDecodeIpnsV2Record(ipnsName, new Uint8Array(await res.arrayBuffer()));
            if (dec.ok && dec.embeddedBytes) {
              const v = await verifyEnvelope(dec.embeddedBytes);
              if (v.signatureOk && typeof v.envelope?.senderPrismId === 'string') {
                return v.envelope.senderPrismId;
              }
            }
          }
        } finally {
          if (timer) clearTimeout(timer);
        }
      } catch {
        // Offline tolerance
      }
    }
  }

  return null;
}

function buildInstanceIdentity(record: RootIdentityRecord): PrismInstanceIdentity {
  const pub: JsonWebKey = {
    kty: 'EC',
    crv: 'P-256',
    x: record.privateKeyJwk.x,
    y: record.privateKeyJwk.y,
    ext: true,
  };
  const isPhone =
    typeof navigator !== 'undefined' && /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent || '');
  return {
    schema: 'verdant/prism-identity/1',
    prismId: record.prismId,
    serviceInstanceId: record.serviceInstanceId || `inst-${record.prismId.replace(/^prism:/, '')}`,
    publicKeyJwk: pub,
    privateKeyJwk: record.privateKeyJwk,
    createdAt: record.createdAt || new Date().toISOString(),
    carrier: isPhone ? 'phone' : 'browser',
  };
}

let cachedBootPromise: Promise<BootedRootIdentity> | null = null;
let cachedBootResult: BootedRootIdentity | null = null;

export interface BootBrowserRootIdentityOptions {
  readonly custody?: RootCustodyStore;
  readonly legacy?: LegacyStorageLike;
  readonly storage?: StorageManager;
  readonly chainSigner?: string | null;
  readonly threadsHeld?: boolean;
  readonly slug?: string;
  readonly routingUrl?: string;
  readonly fetchImpl?: typeof fetch;
  /** Bypass the module singleton cache (used by tests and explicit reload checks). */
  readonly bypassCache?: boolean;
}

/**
 * Single authoritative entry point for booting a VerdantUI browser profile's root Prism identity.
 * Every caller (`DeviceSyncSection`, `verdantStitchSync`, `verdantIpnsMailbox`, `verdantMessagingStore`)
 * resolves through this function so the same browser profile ALWAYS keeps one durable Prism ID.
 */
export async function bootBrowserRootIdentity(
  opts: BootBrowserRootIdentityOptions = {},
): Promise<BootedRootIdentity> {
  const useSingleton = !opts.bypassCache && !opts.custody && !opts.legacy;
  if (useSingleton && cachedBootResult) return cachedBootResult;
  if (useSingleton && cachedBootPromise) return cachedBootPromise;

  const run = async (): Promise<BootedRootIdentity> => {
    const custody = opts.custody ?? openRootIdentityCustody();
    const legacy = opts.legacy ?? getDefaultLegacyStorage();
    const rawStorage =
      opts.storage ?? (typeof navigator !== 'undefined' ? navigator.storage : undefined);
    const storage = rawStorage
      ? {
          persist: () =>
            new Promise<boolean>((resolve) => {
              const timer = setTimeout(() => resolve(false), 2_000);
              Promise.resolve(rawStorage.persist())
                .then((res) => {
                  clearTimeout(timer);
                  resolve(Boolean(res));
                })
                .catch(() => {
                  clearTimeout(timer);
                  resolve(false);
                });
            }),
        }
      : undefined;

    // Peek legacy mailbox metadata BEFORE bootIdentity migrates & deletes legacy localStorage keys
    const legacyMailboxRaw = parseJsonSafe(legacy.getItem(LEGACY.mailbox)) as {
      lastEnvelopeJson?: string;
      lastEnvelopeId?: string;
      lastEnvelopeDigest?: string;
    } | null;

    let chainSigner = opts.chainSigner ?? null;
    if (chainSigner === null) {
      const existingRoot = await custody.get(ROOT).catch(() => null);
      if (!existingRoot) {
        chainSigner = await discoverLegacyChainSigner(legacy, {
          routingUrl: opts.routingUrl,
          fetchImpl: opts.fetchImpl,
        });
      }
    }

    const threadsHeld = opts.threadsHeld ?? detectThreadsHeld(legacy);
    const booted = (await (bootIdentity as unknown as (arg: Record<string, unknown>) => Promise<unknown>)({
      custody,
      legacy,
      chainSigner,
      threadsHeld,
      storage,
      slug: opts.slug ?? '',
    })) as {
      prismId: string;
      linked: string[];
      keys: {
        vapid: JsonWebKey;
        hpke: JsonWebKey;
        ipns: JsonWebKey | Ed25519IpnsKeypair;
        ipnsSequence?: number;
        ipnsLastEnvelopeJson?: string;
        ipnsLastEnvelopeId?: string;
        ipnsLastEnvelopeDigest?: string;
      };
      bound: string[];
      persisted: boolean;
      boot: 'loaded' | 'migrated' | 'minted';
    };

    // Preserve lastEnvelope* metadata on migration inside the single IndexedDB root record
    let rootRecord = await custody.get(ROOT);
    if (!rootRecord) {
      throw new Refusal('ERR_ROOT_IDENTITY_UNAVAILABLE', 'root record disappeared after boot');
    }
    if (
      booted.boot === 'migrated' &&
      legacyMailboxRaw?.lastEnvelopeJson &&
      !rootRecord.boundKeys?.ipnsLastEnvelopeJson
    ) {
      rootRecord = {
        ...rootRecord,
        boundKeys: {
          ...(rootRecord.boundKeys ?? {}),
          ipnsLastEnvelopeJson: legacyMailboxRaw.lastEnvelopeJson,
          ...(legacyMailboxRaw.lastEnvelopeId
            ? { ipnsLastEnvelopeId: legacyMailboxRaw.lastEnvelopeId }
            : {}),
          ...(legacyMailboxRaw.lastEnvelopeDigest
            ? { ipnsLastEnvelopeDigest: legacyMailboxRaw.lastEnvelopeDigest }
            : {}),
        },
      };
      await custody.put(ROOT, rootRecord);
    }

    const mailboxKeypair = isEd25519IpnsKeypair(booted.keys.ipns)
      ? booted.keys.ipns
      : ed25519JwkToIpnsKeypair(booted.keys.ipns);

    const result: BootedRootIdentity = {
      prismId: booted.prismId,
      linked: [...booted.linked],
      keys: booted.keys,
      bound: [...booted.bound],
      persisted: booted.persisted,
      boot: booted.boot,
      instanceIdentity: buildInstanceIdentity(rootRecord),
      mailboxKeypair,
      mailboxSequence: Number(rootRecord.boundKeys?.ipnsSequence ?? booted.keys.ipnsSequence ?? 0),
      mailboxLastEnvelopeJson: rootRecord.boundKeys?.ipnsLastEnvelopeJson,
      mailboxLastEnvelopeId: rootRecord.boundKeys?.ipnsLastEnvelopeId,
      mailboxLastEnvelopeDigest: rootRecord.boundKeys?.ipnsLastEnvelopeDigest,
    };

    if (useSingleton) {
      cachedBootResult = result;
    }
    return result;
  };

  if (useSingleton) {
    cachedBootPromise = run().catch((err) => {
      cachedBootPromise = null;
      throw err;
    });
    return cachedBootPromise;
  }
  return run();
}

/**
 * Updates the monotonic IPNS sequence and last published envelope metadata inside the
 * single IndexedDB `verdant/root-identity/1` record (never splitting back into `localStorage`).
 */
export async function updateRootMailboxProgress(
  progress: {
    readonly keypair: Ed25519IpnsKeypair;
    readonly sequence: number;
    readonly lastEnvelopeJson?: string;
    readonly lastEnvelopeId?: string;
    readonly lastEnvelopeDigest?: string;
  },
  custody: RootCustodyStore = openRootIdentityCustody(),
): Promise<void> {
  const root = await custody.get(ROOT);
  if (!root) {
    throw new Refusal(
      'ERR_ROOT_IDENTITY_UNAVAILABLE',
      'cannot persist mailbox progress without a root identity in custody',
    );
  }
  const currentSeq = Number(root.boundKeys?.ipnsSequence ?? 0);
  if (progress.sequence < currentSeq) {
    throw new Refusal(
      'ERR_SEQUENCE_REGRESSION',
      `IPNS sequence ${progress.sequence} is below held sequence ${currentSeq}`,
    );
  }
  const unchanged =
    currentSeq === progress.sequence &&
    root.boundKeys?.ipns?.ipnsName === progress.keypair.ipnsName &&
    root.boundKeys?.ipns?.publicKeyJwk?.x === progress.keypair.publicKeyJwk?.x &&
    (progress.lastEnvelopeId === undefined ||
      root.boundKeys?.ipnsLastEnvelopeId === progress.lastEnvelopeId) &&
    (progress.lastEnvelopeDigest === undefined ||
      root.boundKeys?.ipnsLastEnvelopeDigest === progress.lastEnvelopeDigest) &&
    (progress.lastEnvelopeJson === undefined ||
      root.boundKeys?.ipnsLastEnvelopeJson === progress.lastEnvelopeJson);
  if (!unchanged) {
    const updated: RootIdentityRecord = {
      ...root,
      boundKeys: {
        ...(root.boundKeys ?? {}),
        ipns: progress.keypair,
        ipnsSequence: progress.sequence,
        ...(progress.lastEnvelopeJson !== undefined
          ? { ipnsLastEnvelopeJson: progress.lastEnvelopeJson }
          : {}),
        ...(progress.lastEnvelopeId !== undefined
          ? { ipnsLastEnvelopeId: progress.lastEnvelopeId }
          : {}),
        ...(progress.lastEnvelopeDigest !== undefined
          ? { ipnsLastEnvelopeDigest: progress.lastEnvelopeDigest }
          : {}),
      },
    };
    await custody.put(ROOT, updated);
  }
  if (cachedBootResult && custody === openRootIdentityCustody()) {
    cachedBootResult = {
      ...cachedBootResult,
      mailboxKeypair: progress.keypair,
      mailboxSequence: progress.sequence,
      mailboxLastEnvelopeJson: progress.lastEnvelopeJson ?? cachedBootResult.mailboxLastEnvelopeJson,
      mailboxLastEnvelopeId: progress.lastEnvelopeId ?? cachedBootResult.mailboxLastEnvelopeId,
      mailboxLastEnvelopeDigest:
        progress.lastEnvelopeDigest ?? cachedBootResult.mailboxLastEnvelopeDigest,
    };
  }
}

/**
 * Checks thread visibility through Studio's `threadVisible(thread, identity)` over the full
 * linked Prism ID set, returning `true` iff at least one linked Prism ID is a participant.
 */
export function isThreadVisibleForLinkedIds(
  thread: { readonly id: string; readonly participants: readonly { readonly prismId: string }[] },
  linkedPrismIds: readonly string[],
): boolean {
  try {
    threadVisible(
      { id: thread.id, participants: thread.participants.map((p) => p.prismId) },
      { linked: [...linkedPrismIds] },
    );
    return true;
  } catch {
    return false;
  }
}

/** Test-only helper to reset the in-memory singleton cache between isolated test cases. */
export function resetRootIdentityCacheForTests(): void {
  cachedBootPromise = null;
  cachedBootResult = null;
  cachedCustodyStore = null;
  memoryCustodyMap.clear();
}
