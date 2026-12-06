/**
 * End-to-End Encrypted Chat & Custody Archive (`src/engine/verdantEncryptedChat.ts`)
 *
 * Thin host glue over Studio's verified `src/generated/studio/push-engine.mjs`
 * (RFC 9180 HPKE `DHKEM(X25519,HKDF-SHA256)/HKDF-SHA256/ChaCha20Poly1305`):
 *   - Seals chat events and thread updates per-recipient so NO plaintext message
 *     bodies, titles, or attachments ever appear on public IPNS or wire logs.
 *   - Persists encrypted chat history in IndexedDB (`verdant-encrypted-archive-v1`)
 *     sealed to the browser profile's own HKDF-derived HPKE key so migrated history
 *     survives reloads and unlinking of legacy plaintext IPNS heads.
 */

import * as PushEngine from '../generated/studio/push-engine.mjs';
import { isNonFatalCustodyStorageError } from './verdantRootIdentity';

export const ENCRYPTED_CHAT_SCHEMA = 'verdant/encrypted-chat/1' as const;
export const SUBSTRATE_PROFILE_SCHEMA = 'verdant/substrate-profile/1' as const;
export const HPKE_SUITE_ID =
  'DHKEM(X25519,HKDF-SHA256)/HKDF-SHA256/ChaCha20Poly1305' as const;

export interface SubstrateProfileRecord {
  readonly schema: typeof SUBSTRATE_PROFILE_SCHEMA;
  readonly prismId: string;
  readonly peerId?: string;
  readonly label?: string;
  readonly kind?: 'human' | 'agent';
  readonly substrates?: readonly string[];
  readonly transports?: readonly string[];
  readonly inboundReach?: string;
  readonly hpkePublicKey: string;
  readonly vapidPublicKey?: string;
  readonly ipnsMailbox?: string;
  readonly publicKeyJwk?: JsonWebKey;
  readonly updatedAt: string;
}

export interface SealedRecipientBox {
  readonly enc: string;
  readonly ct: string;
}

export interface SealedChatEnvelopePayload {
  readonly type: typeof ENCRYPTED_CHAT_SCHEMA;
  readonly schema: typeof ENCRYPTED_CHAT_SCHEMA;
  readonly suite: typeof HPKE_SUITE_ID;
  readonly threadId: string;
  readonly senderPrismId: string;
  readonly at: string;
  readonly recipients: Readonly<Record<string, SealedRecipientBox>>;
}

const te = new TextEncoder();
const td = new TextDecoder();

/**
 * Seals an inner thread payload (create, update, or signed thread-event) to each
 * participant's advertised X25519 HPKE public key via Studio's `sealOffer`.
 */
export async function sealChatPayload(params: {
  readonly threadId: string;
  readonly senderPrismId: string;
  readonly innerPayload: Readonly<Record<string, unknown>>;
  readonly innerPayloadForRecipient?: (prismId: string) => Readonly<Record<string, unknown>>;
  readonly recipientHpkeKeys: Readonly<Record<string, string>>;
  readonly at?: string;
}): Promise<SealedChatEnvelopePayload> {
  const entries = Object.entries(params.recipientHpkeKeys).filter(
    ([id, pk]) => id.startsWith('prism:') && typeof pk === 'string' && pk.length > 0,
  );
  if (entries.length === 0) {
    throw new Error('refused ERR_NO_RECIPIENT_KEYS: at least one recipient HPKE public key is required');
  }
  const defaultPlaintext = params.innerPayloadForRecipient
    ? null
    : te.encode(JSON.stringify(params.innerPayload));
  const recipients: Record<string, SealedRecipientBox> = {};
  for (const [prismId, pkB64u] of entries) {
    const pkBytes = PushEngine.unb64u(pkB64u);
    const recipientPlaintext = params.innerPayloadForRecipient
      ? te.encode(JSON.stringify(params.innerPayloadForRecipient(prismId)))
      : defaultPlaintext!;
    const { enc, ct } = await PushEngine.sealOffer(pkBytes, recipientPlaintext);
    recipients[prismId] = {
      enc: PushEngine.b64u(enc),
      ct: PushEngine.b64u(ct),
    };
  }
  return {
    type: ENCRYPTED_CHAT_SCHEMA,
    schema: ENCRYPTED_CHAT_SCHEMA,
    suite: HPKE_SUITE_ID,
    threadId: params.threadId,
    senderPrismId: params.senderPrismId,
    at: params.at ?? new Date().toISOString(),
    recipients,
  };
}

/**
 * Opens a `verdant/encrypted-chat/1` payload for any matching Prism ID in `recipientPrismIds`
 * using the profile's HKDF-derived X25519 HPKE private JWK. Returns `null` if not addressed to us.
 */
export async function openChatPayload<T = Record<string, unknown>>(params: {
  readonly sealed: SealedChatEnvelopePayload;
  readonly recipientPrismIds: readonly string[];
  readonly hpkePrivateJwk: JsonWebKey;
}): Promise<T | null> {
  if (!params.sealed || params.sealed.schema !== ENCRYPTED_CHAT_SCHEMA || !params.sealed.recipients) {
    return null;
  }
  const matchId = params.recipientPrismIds.find((id) =>
    Object.prototype.hasOwnProperty.call(params.sealed.recipients, id),
  );
  if (!matchId) return null;
  const box = params.sealed.recipients[matchId];
  if (!box?.enc || !box?.ct || !params.hpkePrivateJwk?.d) return null;
  const sk = await PushEngine.x25519Private(PushEngine.unb64u(params.hpkePrivateJwk.d));
  const pt = await PushEngine.openOffer(sk, PushEngine.unb64u(box.enc), PushEngine.unb64u(box.ct));
  return JSON.parse(td.decode(pt)) as T;
}

const ARCHIVE_DB_NAME = 'verdant-encrypted-archive-v1';
const ARCHIVE_STORE_NAME = 'sealed';
const ARCHIVE_IDB_TIMEOUT_MS = 3_000;
const memoryArchive = new Map<string, SealedRecipientBox>();
const memoryArchiveRetired = new Set<string>();

export class EncryptedArchiveConflict extends Error {}

function isNonFatalArchiveError(err: unknown): boolean {
  if (isNonFatalCustodyStorageError(err)) return true;
  const msg = err instanceof Error ? err.message : typeof err === 'string' ? err : '';
  return /timed out/i.test(msg);
}

function openArchiveDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      reject(new Error('IndexedDB archive open timed out'));
    }, ARCHIVE_IDB_TIMEOUT_MS);
    const req = indexedDB.open(ARCHIVE_DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(ARCHIVE_STORE_NAME)) {
        db.createObjectStore(ARCHIVE_STORE_NAME);
      }
    };
    req.onsuccess = () => {
      if (settled) {
        try {
          req.result.close();
        } catch {
          // Ignore late close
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
      reject(req.error ?? new Error('IndexedDB archive open failed'));
    };
    req.onblocked = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new Error('IndexedDB archive open blocked'));
    };
  });
}

function admissionMarkerKey(key: string): string {
  return 'stitch-ipns-admitted-v1/' + key;
}

/** Markers are scoped to the identity, recipient key and signed outer digest in the pending key. */
export async function hasArchivedIpnsPacket(key: string, hpke: JsonWebKey): Promise<boolean> {
  const marker = await loadEncryptedChatArchive<{ admitted: string }>(admissionMarkerKey(key), hpke, true);
  if (marker === null) return false;
  if (marker.admitted !== key) throw new Error('Invalid encrypted mailbox admission marker.');
  return true;
}

async function sealArchiveValue(data: unknown, pk: Uint8Array): Promise<SealedRecipientBox> {
  const { enc, ct } = await PushEngine.sealOffer(pk, te.encode(JSON.stringify(data)));
  return { enc: PushEngine.b64u(enc), ct: PushEngine.b64u(ct) };
}

/**
 * Persists encrypted chat history in IndexedDB sealed to the profile's own HPKE key.
 */
export async function saveEncryptedChatArchive(
  key: string,
  data: unknown,
  hpkePublicB64u: string,
  options: {
    readonly retireKeys?: readonly string[];
    readonly admittedKeys?: readonly string[];
    readonly guardAdmissionWith?: JsonWebKey;
    readonly durability?: IDBTransactionDurability;
    readonly expectedVersion?: string | null;
    readonly committed?: (version: string) => void;
  } = {},
): Promise<void> {
  const pk = PushEngine.unb64u(hpkePublicB64u);
  const box = await sealArchiveValue(data, pk);
  const markers = await Promise.all((options.admittedKeys ?? []).map(async admitted =>
    [admissionMarkerKey(admitted), await sealArchiveValue({ admitted }, pk)] as const));
  const guard = options.guardAdmissionWith;
  const verifyGuard = async () => {
    if (!guard || !await hasArchivedIpnsPacket(key, guard)) throw new Error('Missing encrypted mailbox admission marker.');
  };
  if (typeof indexedDB === 'undefined') {
    if (guard && memoryArchive.has(admissionMarkerKey(key))) return verifyGuard();
    if (options.expectedVersion !== undefined && options.expectedVersion !== (memoryArchive.get(key)?.enc ?? null)) {
      throw new EncryptedArchiveConflict('Encrypted archive changed before commit.');
    }
    memoryArchive.set(key, box);
    memoryArchiveRetired.delete(key);
    for (const [mk, marker] of markers) {
      memoryArchive.set(mk, marker);
      memoryArchiveRetired.delete(mk);
    }
    for (const old of options.retireKeys ?? []) {
      memoryArchive.delete(old);
      memoryArchiveRetired.add(old);
    }
    options.committed?.(box.enc);
    return;
  }
  let alreadyAdmitted = false;
  try {
    const db = await openArchiveDb();
    await new Promise<void>((resolve, reject) => {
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
      const tx = db.transaction(ARCHIVE_STORE_NAME, 'readwrite', { durability: options.durability ?? 'default' });
      timer = setTimeout(() => {
        try {
          tx.abort();
        } catch {
          // Ignore abort error
        }
        finishReject(new Error('IndexedDB archive put timed out'));
      }, ARCHIVE_IDB_TIMEOUT_MS);
      const store = tx.objectStore(ARCHIVE_STORE_NAME);
      let conflict = false;
      const commit = () => {
        store.put(box, key);
        for (const [mk, marker] of markers) store.put(marker, mk);
        for (const old of options.retireKeys ?? []) store.delete(old);
      };
      const checkVersion = () => {
        if (options.expectedVersion === undefined) { commit(); return; }
        const prior = store.get(key);
        prior.onsuccess = () => {
          const priorEnc = memoryArchiveRetired.has(key)
            ? null
            : (memoryArchive.get(key)?.enc ?? (prior.result as SealedRecipientBox | undefined)?.enc ?? null);
          if (priorEnc === options.expectedVersion) commit();
          else { conflict = true; tx.abort(); }
        };
        prior.onerror = () => finishReject(prior.error ?? new Error('IndexedDB archive get failed'));
      };
      if (guard) {
        if (memoryArchive.has(admissionMarkerKey(key))) {
          alreadyAdmitted = true;
          finishResolve();
          return;
        }
        const marker = store.getKey(admissionMarkerKey(key));
        marker.onsuccess = () => {
          if (marker.result !== undefined && !memoryArchiveRetired.has(admissionMarkerKey(key))) {
            alreadyAdmitted = true;
          } else checkVersion();
        };
        marker.onerror = () => finishReject(marker.error ?? new Error('IndexedDB archive marker failed'));
      } else checkVersion();
      tx.oncomplete = finishResolve;
      tx.onabort = tx.onerror = () => {
        finishReject(
          conflict
            ? new EncryptedArchiveConflict('Encrypted archive changed before commit.')
            : tx.error ?? new Error('IndexedDB archive put failed'),
        );
      };
    });
    if (alreadyAdmitted) return verifyGuard();
    memoryArchive.delete(key);
    memoryArchiveRetired.delete(key);
    for (const [mk] of markers) {
      memoryArchive.delete(mk);
      memoryArchiveRetired.delete(mk);
    }
    for (const old of options.retireKeys ?? []) {
      memoryArchive.delete(old);
      memoryArchiveRetired.delete(old);
    }
    options.committed?.(box.enc);
  } catch (err) {
    if (err instanceof EncryptedArchiveConflict) throw err;
    if (isNonFatalArchiveError(err)) {
      if (guard && memoryArchive.has(admissionMarkerKey(key))) return verifyGuard();
      if (
        memoryArchive.has(key) &&
        options.expectedVersion !== undefined &&
        options.expectedVersion !== memoryArchive.get(key)!.enc
      ) {
        throw new EncryptedArchiveConflict('Encrypted archive changed before commit.');
      }
      memoryArchive.set(key, box);
      memoryArchiveRetired.delete(key);
      for (const [mk, mv] of markers) {
        memoryArchive.set(mk, mv);
        memoryArchiveRetired.delete(mk);
      }
      for (const old of options.retireKeys ?? []) {
        memoryArchive.delete(old);
        memoryArchiveRetired.add(old);
      }
      options.committed?.(box.enc);
      return;
    }
    throw err;
  }
}

/**
 * Loads and decrypts archived chat history from IndexedDB using the profile's own HPKE key.
 */
export async function loadEncryptedChatArchive<T = unknown>(
  key: string,
  hpkePrivateJwk: JsonWebKey,
  strict = false,
  observedVersion?: (version: string | null) => void,
): Promise<T | null> {
  if (!hpkePrivateJwk?.d) return null;
  if (memoryArchiveRetired.has(key)) {
    observedVersion?.(null);
    return null;
  }
  let box: SealedRecipientBox | null = null;
  if (memoryArchive.has(key)) {
    box = memoryArchive.get(key) ?? null;
  } else if (typeof indexedDB === 'undefined') {
    box = null;
  } else {
    try {
      const db = await openArchiveDb();
      box = await new Promise<SealedRecipientBox | null>((resolve, reject) => {
        let settled = false;
        let resultBox: SealedRecipientBox | null = null;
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
          resolve(resultBox);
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
        const tx = db.transaction(ARCHIVE_STORE_NAME, 'readonly');
        timer = setTimeout(() => {
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          finishReject(new Error('IndexedDB archive get timed out'));
        }, ARCHIVE_IDB_TIMEOUT_MS);
        const req = tx.objectStore(ARCHIVE_STORE_NAME).get(key);
        req.onsuccess = () => {
          resultBox = (req.result as SealedRecipientBox | undefined) ?? null;
        };
        req.onerror = () => finishReject(req.error ?? new Error('IndexedDB archive get failed'));
        tx.onerror = tx.onabort = () =>
          finishReject(tx.error ?? req.error ?? new Error('IndexedDB archive get failed'));
        tx.oncomplete = finishResolve;
      });
    } catch (error) {
      if (strict && !isNonFatalArchiveError(error)) throw error;
      box = null;
    }
  }
  if (!box) { observedVersion?.(null); return null; }
  if (!box.enc || !box.ct) {
    if (strict) throw new Error('Malformed encrypted chat archive.');
    return null;
  }
  try {
    const sk = await PushEngine.x25519Private(PushEngine.unb64u(hpkePrivateJwk.d));
    const pt = await PushEngine.openOffer(sk, PushEngine.unb64u(box.enc), PushEngine.unb64u(box.ct));
    const decoded = JSON.parse(td.decode(pt)) as T;
    observedVersion?.(box.enc);
    return decoded;
  } catch (error) {
    if (strict) throw error;
    return null;
  }
}

/** Capture a finite upper bound for a recovery scan even when another tab keeps appending. */
export async function lastEncryptedArchiveKey(prefix: string): Promise<string | undefined> {
  let memLast: string | undefined;
  for (const key of memoryArchive.keys()) {
    if (key.startsWith(prefix) && !memoryArchiveRetired.has(key) && (!memLast || key > memLast)) {
      memLast = key;
    }
  }
  if (typeof indexedDB === 'undefined') {
    return memLast;
  }
  let idbLast: string | undefined;
  try {
    const db = await openArchiveDb();
    try {
      const range = IDBKeyRange.bound(prefix, prefix + '\uffff', true, true);
      idbLast = await new Promise<string | undefined>((resolve, reject) => {
        let settled = false;
        const tx = db.transaction(ARCHIVE_STORE_NAME, 'readonly');
        const timer = setTimeout(() => {
          if (settled) return;
          settled = true;
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          reject(new Error('IndexedDB archive cursor timed out'));
        }, ARCHIVE_IDB_TIMEOUT_MS);
        const request = tx.objectStore(ARCHIVE_STORE_NAME).openKeyCursor(range, 'prev');
        request.onsuccess = () => {
          const cursor = request.result;
          if (!cursor) {
            if (!settled) {
              settled = true;
              clearTimeout(timer);
              resolve(undefined);
            }
            return;
          }
          const k = String(cursor.key);
          if (memoryArchiveRetired.has(k)) {
            cursor.continue();
            return;
          }
          if (!settled) {
            settled = true;
            clearTimeout(timer);
            resolve(k);
          }
        };
        request.onerror = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(request.error);
        };
        tx.onerror = tx.onabort = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(tx.error ?? request.error ?? new Error('IndexedDB key cursor failed'));
        };
      });
    } finally {
      db.close();
    }
  } catch (err) {
    if (!isNonFatalArchiveError(err)) throw err;
  }
  if (idbLast && memLast) return idbLast > memLast ? idbLast : memLast;
  return idbLast ?? memLast;
}

/** Enumerate one bounded page of local encrypted records without decrypting the other rooms. */
export async function listEncryptedArchiveKeys(prefix: string, after = '', limit = 16): Promise<string[]> {
  const lower = after.startsWith(prefix) ? after : prefix;
  const memKeys = [...memoryArchive.keys()].filter(
    (key) => key.startsWith(prefix) && key > lower && !memoryArchiveRetired.has(key),
  );
  if (typeof indexedDB === 'undefined') {
    return memKeys.sort().slice(0, limit);
  }
  let idbKeys: string[] = [];
  try {
    const db = await openArchiveDb();
    try {
      const range = IDBKeyRange.bound(lower, prefix + '\uffff', true, true);
      idbKeys = await new Promise<string[]>((resolve, reject) => {
        let settled = false;
        const tx = db.transaction(ARCHIVE_STORE_NAME, 'readonly');
        const timer = setTimeout(() => {
          if (settled) return;
          settled = true;
          try {
            tx.abort();
          } catch {
            // Ignore abort error
          }
          reject(new Error('IndexedDB archive getAllKeys timed out'));
        }, ARCHIVE_IDB_TIMEOUT_MS);
        const read = tx.objectStore(ARCHIVE_STORE_NAME).getAllKeys(range, limit + memoryArchiveRetired.size);
        read.onsuccess = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve(read.result.map(String));
        };
        read.onerror = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(read.error);
        };
        tx.onerror = tx.onabort = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(tx.error ?? read.error ?? new Error('IndexedDB getAllKeys failed'));
        };
      });
    } finally {
      db.close();
    }
  } catch (err) {
    if (!isNonFatalArchiveError(err)) throw err;
  }
  const merged = new Set<string>();
  for (const k of idbKeys) {
    if (!memoryArchiveRetired.has(k)) merged.add(k);
  }
  for (const k of memKeys) merged.add(k);
  return [...merged].sort().slice(0, limit);
}
