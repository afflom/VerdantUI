import assert from 'node:assert/strict';
import test from 'node:test';
import {createPrismIdentity} from './stitchKernelCustody';
import {createSignedEnvelopeV2} from './verdantEnvelopeV2';
import {createEd25519IpnsKeypair, createSignedIpnsV2Record, deriveEd25519IpnsName, extractEd25519PubKeyFromIpnsName, encodeIdentityCidV1} from './verdantOpenTransport';
import {commitVerifiedMailboxHead, readVerifiedMailboxHead} from './verdantVerifiedMailboxHead';

async function fixture() {
  const signer = await createPrismIdentity();
  const key = await createEd25519IpnsKeypair();
  const name = key.ipnsName;
  const value = async (body: string, mailbox = name) => {
    const env = await createSignedEnvelopeV2(signer, {deliveryClass: 'persistent', payloadKind: 'catalog-pin',
      destinationKeyId: signer.prismId, payload: {ipnsMailbox: mailbox, body}});
    return '/ipfs/' + encodeIdentityCidV1(new TextEncoder().encode(JSON.stringify(env)));
  };
  const record = (sequence: number, value: string, validityMs = 90000) => createSignedIpnsV2Record({
    sequence, value, privateKeyJwk: key.privateKeyJwk, validityMs, v2Only: true,
  });
  return {name, value, record};
}

test('the durable mailbox winner combines concurrent sequence advances and ignores later stale reads', async () => {
  const {name,value,record} = await fixture();
  const values = await Promise.all([1,2,3].map(async seq => record(seq, await value(String(seq)))));
  await Promise.all([2,0,1,2,0].map(i => commitVerifiedMailboxHead(name, values[i]!)));
  assert.deepEqual(await readVerifiedMailboxHead(name), values[2]);
  const alias = deriveEd25519IpnsName(extractEd25519PubKeyFromIpnsName(name), 'base32');
  assert.deepEqual(await readVerifiedMailboxHead(alias), values[2]);
  assert.deepEqual((await commitVerifiedMailboxHead(alias, values[0]!)).bytes, values[2]);
});

test('equivocation at one sequence stays ambiguous until a strictly newer signed record arrives', async () => {
  const {name, value, record} = await fixture();
  const v = await value('A');
  const first = await record(3, v), refresh = await record(3, v, 180000);
  await commitVerifiedMailboxHead(name, first);
  assert.deepEqual((await commitVerifiedMailboxHead(name, refresh)).bytes, refresh);
  const other = await record(3, await value('B'));
  assert.deepEqual(await commitVerifiedMailboxHead(name, other), {conflict:true, bytes:null});
  assert.equal(await readVerifiedMailboxHead(name), null);
  assert.equal((await commitVerifiedMailboxHead(name, first)).conflict, true);
  assert.equal((await commitVerifiedMailboxHead(name, await record(2,v))).conflict, true);
  const newer = await record(4, v);
  assert.deepEqual(await commitVerifiedMailboxHead(name,newer),{bytes:newer,conflict:false});
});

test('an expired verified higher sequence remains a floor and can renew with a fresh signed validity', async t => {
  const {name,value,record} = await fixture();
  const val = await value('head');
  const lower = await record(1, val, 90000);
  const head = await record(2, val, 4000);
  await commitVerifiedMailboxHead(name,head);
  const now = Date.now();
  t.mock.method(Date,'now',()=>now+10000);
  assert.equal(await readVerifiedMailboxHead(name), null);
  assert.equal((await commitVerifiedMailboxHead(name,lower)).bytes,null);
  const renewal = await record(2,val);
  assert.deepEqual((await commitVerifiedMailboxHead(name,renewal)).bytes,renewal);
});

test('raw length, P256 payload mailbox binding, record ownership and signature are checked before advancing',async()=>{
  const {name,value,record}=await fixture();
  const other=await fixture();
  const good=await record(1,await value('ok'));
  await commitVerifiedMailboxHead(name,good);
  const wrong=await record(2,await value('misbound',other.name));
  const invalid=good.slice();invalid[invalid.length-1]^=1;
  for (const bytes of [wrong, invalid, new Uint8Array(10241), await other.record(10,await other.value('wrong owner'))]) {
    assert.equal((await commitVerifiedMailboxHead(name,bytes)).bytes,null);
    assert.deepEqual(await readVerifiedMailboxHead(name),good);
  }
});

test('falls back to in-memory monotonicity and conflict detection when IndexedDB aborts with QuotaExceededError', async () => {
  const {name, value, record} = await fixture();
  const origDesc = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
  const stores = new Map<string, Map<string, unknown>>();
  const mockIdb = {
    open(_name: string, _version?: number) {
      const req: Record<string, unknown> = {error: null, onupgradeneeded: null, onsuccess: null, onerror: null, onblocked: null};
      const db = {
        objectStoreNames: {contains: (s: string) => stores.has(s)},
        createObjectStore: (s: string) => { stores.set(s, new Map()); },
        close() {},
        transaction(s: string, mode: 'readonly' | 'readwrite') {
          let map = stores.get(s);
          if (!map) {
            map = new Map();
            stores.set(s, map);
          }
          const tx: Record<string, unknown> = {error: null, oncomplete: null, onerror: null, onabort: null};
          let pending = 0;
          tx.objectStore = () => ({
            get(k: string) {
              pending += 1;
              const r: Record<string, unknown> = {result: undefined, error: null, onsuccess: null, onerror: null};
              queueMicrotask(() => {
                pending -= 1;
                r.result = map!.get(k);
                (r.onsuccess as (() => void) | null)?.();
                if (pending === 0) (tx.oncomplete as (() => void) | null)?.();
              });
              return r;
            },
            put() {
              pending += 1;
              queueMicrotask(() => {
                pending -= 1;
                if (mode === 'readwrite') {
                  tx.error = new DOMException('Quota exceeded', 'QuotaExceededError');
                  (tx.onabort as (() => void) | null)?.();
                  return;
                }
                if (pending === 0) (tx.oncomplete as (() => void) | null)?.();
              });
              return {};
            },
          });
          return tx;
        },
      };
      req.result = db;
      queueMicrotask(() => {
        (req.onupgradeneeded as (() => void) | null)?.();
        (req.onsuccess as (() => void) | null)?.();
      });
      return req;
    },
  };
  Object.defineProperty(globalThis, 'indexedDB', {value: mockIdb, configurable: true, writable: true});

  try {
    const v1 = await value('first');
    const first = await record(2, v1);
    const lower = await record(1, v1);
    const fork = await record(2, await value('fork'));
    const second = await record(3, await value('second'));

    assert.deepEqual(await commitVerifiedMailboxHead(name, first), {bytes: first, conflict: false});
    assert.deepEqual(await readVerifiedMailboxHead(name), first);
    assert.deepEqual(await commitVerifiedMailboxHead(name, lower), {bytes: first, conflict: false});
    assert.deepEqual(await commitVerifiedMailboxHead(name, fork), {bytes: null, conflict: true});
    assert.equal(await readVerifiedMailboxHead(name), null);
    assert.deepEqual(await commitVerifiedMailboxHead(name, second), {bytes: second, conflict: false});
    assert.deepEqual(await readVerifiedMailboxHead(name), second);
  } finally {
    if (origDesc) Object.defineProperty(globalThis, 'indexedDB', origDesc);
    else delete (globalThis as {indexedDB?: unknown}).indexedDB;
  }
});
