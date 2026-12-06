import {verifyEnvelopeV2} from './verdantEnvelopeV2';
import {deriveEd25519IpnsName, extractEd25519PubKeyFromIpnsName, verifyAndDecodeIpnsV2Record} from './verdantOpenTransport';
import {isNonFatalCustodyStorageError} from './verdantRootIdentity';

const DATABASE = 'verdant-verified-mailbox-heads-v1';
const STORE = 'heads';
const MAX_RECORD_BYTES = 10 * 1024;
const HEAD_IDB_TIMEOUT_MS = 3_000;

function isNonFatalHeadStorageError(err: unknown): boolean {
  if (isNonFatalCustodyStorageError(err)) return true;
  const msg = err instanceof Error ? err.message : typeof err === 'string' ? err : '';
  return /timed out/i.test(msg);
}

interface SavedHead {
  generation: string;
  raw: Uint8Array;
  witness?: Uint8Array;
}
interface Head {
  raw: Uint8Array;
  sequence: number;
  value: string;
  expires: number;
  live: boolean;
}
export interface MailboxHeadResult { bytes: Uint8Array | null; conflict: boolean }

const transient = new Map<string, SavedHead>();

function canonicalMailbox(value: unknown): string | null {
  if (typeof value !== 'string' || value.length > 128) return null;
  try { return deriveEd25519IpnsName(extractEd25519PubKeyFromIpnsName(value)); }
  catch { return null; }
}

async function inspect(name: string, raw: Uint8Array): Promise<Head | null> {
  if (!(raw instanceof Uint8Array) || !raw.byteLength || raw.byteLength > MAX_RECORD_BYTES) return null;
  try {
    const signed = await verifyAndDecodeIpnsV2Record(name, raw, {requireSignedFields: true});
    if (!signed.ok || !signed.embeddedBytes || !signed.value || signed.sequence === undefined) return null;
    const expires = Date.parse(signed.validity ?? '');
    if (!Number.isFinite(expires)) return null;
    const parsed: unknown = JSON.parse(new TextDecoder().decode(signed.embeddedBytes));
    const live = await verifyEnvelopeV2(parsed);
    let verified = live;
    if (!live.ok && live.code === 'ERR_EXPIRED') {
      // Preserve an authenticated sequence floor after expiry without authorizing reuse of its contents.
      const issued = Date.parse((parsed as {issuedAt?: string})?.issuedAt ?? '');
      if (!Number.isFinite(issued)) return null;
      verified = await verifyEnvelopeV2(parsed, {nowMs: issued});
    }
    if (!verified.ok || canonicalMailbox(verified.envelope.payload.ipnsMailbox) !== name) return null;
    return {raw, sequence: signed.sequence, value: signed.value, expires, live: live.ok && expires > Date.now()};
  } catch { return null; }
}

async function openStore(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return null;
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      reject(new Error('IndexedDB open timed out'));
    }, HEAD_IDB_TIMEOUT_MS);
    const req = indexedDB.open(DATABASE, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE);
      }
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
    req.onsuccess = () => {
      const db = req.result;
      if (settled) {
        try {
          db.close();
        } catch {
          // Ignore late close
        }
        return;
      }
      settled = true;
      clearTimeout(timer);
      db.onversionchange = () => db.close();
      resolve(db);
    };
  });
}

async function safeOpenStore(): Promise<IDBDatabase | null> {
  try {
    return await openStore();
  } catch (err) {
    if (isNonFatalHeadStorageError(err)) return null;
    throw err;
  }
}

async function load(
  db: IDBDatabase | null,
  name: string,
): Promise<{ readonly row: SavedHead | undefined; readonly fromTransient: boolean }> {
  const transRow = transient.get(name);
  if (!db) return {row: transRow, fromTransient: true};
  let dbRow: SavedHead | undefined;
  try {
    dbRow = await new Promise<SavedHead | undefined>((resolve, reject) => {
      let settled = false;
      const tx = db.transaction(STORE, 'readonly');
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          tx.abort();
        } catch {
          // Ignore abort error
        }
        reject(new Error('IndexedDB load timed out'));
      }, HEAD_IDB_TIMEOUT_MS);
      const read = tx.objectStore(STORE).get(name);
      tx.oncomplete = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(read.result as SavedHead | undefined);
      };
      tx.onerror = tx.onabort = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(tx.error ?? read.error ?? new Error('IndexedDB load aborted'));
      };
    });
  } catch (err) {
    if (isNonFatalHeadStorageError(err)) return {row: transRow, fromTransient: true};
    throw err;
  }
  if (!transRow) return {row: dbRow, fromTransient: false};
  if (!dbRow) return {row: transRow, fromTransient: true};
  const [dbHead, transHead] = await Promise.all([inspect(name, dbRow.raw), inspect(name, transRow.raw)]);
  if (!dbHead) return {row: transRow, fromTransient: true};
  if (!transHead) return {row: dbRow, fromTransient: false};
  if (transHead.sequence > dbHead.sequence) return {row: transRow, fromTransient: true};
  if (transHead.sequence === dbHead.sequence && transRow.witness && !dbRow.witness) {
    return {row: transRow, fromTransient: true};
  }
  return {row: dbRow, fromTransient: false};
}

function replace(db: IDBDatabase | null, name: string, previous: SavedHead | undefined, next: SavedHead): Promise<boolean> {
  if (!db) {
    if (transient.get(name)?.generation !== previous?.generation) return Promise.resolve(false);
    transient.set(name, next);
    return Promise.resolve(true);
  }
  // Compare and write inside the same IndexedDB transaction. WebCrypto verification runs outside it.
  return new Promise((resolve, reject) => {
    let settled = false;
    const tx = db.transaction(STORE, 'readwrite');
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        tx.abort();
      } catch {
        // Ignore abort error
      }
      reject(new Error('IndexedDB replace timed out'));
    }, HEAD_IDB_TIMEOUT_MS);
    const store = tx.objectStore(STORE);
    const read = store.get(name);
    let replaced = false;
    read.onsuccess = () => {
      if ((read.result as SavedHead | undefined)?.generation !== previous?.generation) return;
      store.put(next, name);
      replaced = true;
    };
    tx.oncomplete = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(replaced);
    };
    tx.onerror = tx.onabort = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(tx.error ?? read.error ?? new Error('IndexedDB replace aborted'));
    };
  });
}

async function heldProof(name: string, row: SavedHead | undefined): Promise<{head: Head; conflict: boolean} | null> {
  if (!row) return null;
  const head = await inspect(name, row.raw);
  if (!head || typeof row.generation !== 'string') throw new Error('Stored mailbox head failed verification');
  if (!row.witness) return {head, conflict: false};
  const witness = await inspect(name, row.witness);
  if (!witness || witness.sequence !== head.sequence || witness.value === head.value)
    throw new Error('Stored mailbox conflict proof failed verification');
  return {head, conflict: true};
}

function result(head: Head | null, conflict: boolean): MailboxHeadResult {
  return {bytes: head?.live && head.expires > Date.now() && !conflict ? head.raw.slice() : null, conflict};
}

/** Read the original signed record without consuming a history or admission cursor. */
export async function readVerifiedMailboxHead(mailbox: string): Promise<Uint8Array | null> {
  const name = canonicalMailbox(mailbox);
  if (!name) return null;
  const db = await safeOpenStore();
  try {
    const {row} = await load(db, name);
    const held = await heldProof(name, row);
    return held ? result(held.head, held.conflict).bytes : null;
  } finally { db?.close(); }
}

/** Keep one winning record, plus a second signed witness only when that highest sequence forks. */
export async function commitVerifiedMailboxHead(mailbox: string, bytes: Uint8Array): Promise<MailboxHeadResult> {
  const name = canonicalMailbox(mailbox);
  if (!name) return result(null, false);
  const incoming = bytes.byteLength <= MAX_RECORD_BYTES ? await inspect(name, bytes.slice()) : null;
  if (!incoming?.live) return result(null, false);
  const db = await safeOpenStore();
  try {
    for (;;) {
      const {row, fromTransient} = await load(db, name);
      const held = await heldProof(name, row);
      let next: SavedHead = {generation: crypto.randomUUID(), raw: incoming.raw};
      let conflict = false;
      if (held && row) {
        const old = held.head;
        if (incoming.sequence < old.sequence) return result(old, held.conflict);
        if (incoming.sequence === old.sequence) {
          if (held.conflict) return result(null, true);
          if (old.value !== incoming.value) {
            next = {...next, raw: old.raw, witness: incoming.raw};
            conflict = true;
          } else if (incoming.expires <= old.expires) return result(old, false);
        }
      }
      if (fromTransient) {
        if (transient.get(name)?.generation !== row?.generation) continue;
        transient.set(name, next);
        return result(incoming, conflict);
      }
      try {
        if (await replace(db, name, row, next)) {
          return result(incoming, conflict);
        }
      } catch (err) {
        if (isNonFatalHeadStorageError(err)) {
          transient.set(name, next);
          return result(incoming, conflict);
        }
        throw err;
      }
    }
  } finally { db?.close(); }
}
