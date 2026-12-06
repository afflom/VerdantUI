import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createPrismIdentity } from './stitchKernelCustody';
import {
  VerdantIpnsMailboxClient,
  MemoryMailboxReservationStore,
  fetchPartRecord,
} from './verdantIpnsMailbox';
import {
  isNonFatalCustodyStorageError,
  openRootIdentityCustody,
  resetRootIdentityCacheForTests,
  ROOT,
  updateRootMailboxProgress,
} from './verdantRootIdentity';
import { resetGatewayCooldowns } from './verdantOpenTransport';

describe('VerdantIpnsMailboxClient (browser + MCP public-IPFS IPNS V2 + prev catch-up)', () => {
  it('publishes seq 1 -> seq 2 with automatic V2-only prev archiving, and lets an offline reader recover both messages chronologically', async () => {
    const store = new Map<string, Uint8Array>();
    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      if (!url.pathname.startsWith('/routing/v1/ipns/')) {
        return new Response('not found', { status: 404 });
      }
      const name = decodeURIComponent(url.pathname.slice('/routing/v1/ipns/'.length));
      if (init?.method !== 'PUT') {
        const headerKeys = Object.keys((init?.headers ?? {}) as Record<string, string>).map((k) =>
          k.toLowerCase(),
        );
        // Regression guard: delegated-ipfs.dev rejects Cache-Control in CORS preflight!
        assert.equal(headerKeys.includes('cache-control'), false);
      }
      if (init?.method === 'PUT') {
        const bytes = new Uint8Array(init.body as ArrayBuffer);
        // Enforce real delegated-ipfs.dev 10 KiB IPNS record cap!
        if (bytes.byteLength > 10 * 1024) {
          return new Response('record too large', { status: 400 });
        }
        store.set(name, bytes);
        return new Response(null, { status: 200 });
      }
      const rec = store.get(name);
      if (!rec) return new Response('not found', { status: 404 });
      return new Response(rec.slice(), {
        status: 200,
        headers: { 'Content-Type': 'application/vnd.ipfs.ipns-record' },
      });
    };

    const alexId = await createPrismIdentity({ slug: 'afflom', carrier: 'browser' });
    const writer = new VerdantIpnsMailboxClient({
      routingUrl: 'https://delegated-ipfs.dev',
      fetchImpl: mockFetch,
    });

    const pub1 = await writer.publishEnvelope(alexId, {
      destinationKeyId: 'k51qzi5uqu5dpeer',
      payload: { body: 'first browser message over public IPFS' },
    });
    assert.equal(pub1.seq, 1);
    assert.ok(pub1.ipnsName.startsWith('k51'));

    // Writer advances head to seq 2 — seq 1 is automatically archived into a V2-only prev locator!
    const pub2 = await writer.publishEnvelope(alexId, {
      destinationKeyId: 'k51qzi5uqu5dpeer',
      payload: { body: 'second browser message with prev link' },
    });
    assert.equal(pub2.seq, 2);

    // Offline reader starts from fresh custody (only sees seq 2 at head!)
    const reader = new VerdantIpnsMailboxClient({
      routingUrl: 'https://delegated-ipfs.dev',
      fetchImpl: mockFetch,
    });
    const poll1 = await reader.pollPeerMailbox(pub2.ipnsName);
    assert.equal(poll1.headSeq, 2);
    assert.equal(poll1.recoveredFromPrev, 1);
    assert.equal(poll1.refused.length, 0);
    assert.equal(poll1.envelopes.length, 2);
    assert.equal(poll1.envelopes[0].id, pub1.envelope.id);
    assert.equal((poll1.envelopes[0].payload as { body: string }).body, 'first browser message over public IPFS');
    assert.equal(poll1.envelopes[1].id, pub2.envelope.id);
    assert.equal((poll1.envelopes[1].payload as { body: string }).body, 'second browser message with prev link');

    // Second poll with no new sequence returns empty idempotently
    const poll2 = await reader.pollPeerMailbox(pub2.ipnsName);
    assert.equal(poll2.envelopes.length, 0);
  });
});

import { describe as describeCdn, it as itCdn } from 'node:test';
import assertCdn from 'node:assert/strict';
import { ipnsRecordReadUrl, IPNS_READ_VIA_BROWSER, IPNS_READ_VIA_HOST } from './verdantGatewayRegistry';

describeCdn('IPNS record reads keep browser and host CDN cache entries apart', () => {
  itCdn('browsers read under ?via=verdantui and hosts under ?via=verdant-mcp, never the bare path', async () => {
    const { ipnsName: name } = await guardKeypair();
    assertCdn.equal(
      ipnsRecordReadUrl('https://delegated-ipfs.dev/', name),
      `https://delegated-ipfs.dev/routing/v1/ipns/${name}?via=${IPNS_READ_VIA_BROWSER}`,
    );
    assertCdn.equal(
      ipnsRecordReadUrl('https://delegated-ipfs.dev', name, IPNS_READ_VIA_HOST),
      `https://delegated-ipfs.dev/routing/v1/ipns/${name}?via=${IPNS_READ_VIA_HOST}`,
    );
    assertCdn.notEqual(IPNS_READ_VIA_BROWSER, IPNS_READ_VIA_HOST);
  });
});

import { VerdantIpnsMailboxClient as GuardClient } from './verdantIpnsMailbox';
import { createEd25519IpnsKeypair as guardKeypair } from './verdantOpenTransport';
import { createPrismIdentity as guardIdentity } from './stitchKernelCustody';

describeCdn('lastSeqByPeer guard: an unfinished prev walk is resumed, never skipped', () => {
  itCdn('recovers every envelope on the next poll after a prev part could not be read', async () => {
    const records = new Map<string, Uint8Array>();
    let failPartReads = 0;
    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === 'string' ? input : input.toString();
      const name = decodeURIComponent((url.split('/routing/v1/ipns/')[1] ?? '').split('?')[0]);
      if (init?.method === 'PUT') {
        records.set(name, new Uint8Array(init.body as Uint8Array));
        return new Response(null, { status: 200 });
      }
      if (name !== mailboxName && failPartReads > 0) {
        failPartReads -= 1;
        throw new TypeError('Failed to fetch');
      }
      const held = records.get(name);
      if (!held) return new Response(null, { status: 404 });
      return new Response(Buffer.from(held), { status: 200, headers: { 'Content-Type': 'application/vnd.ipfs.ipns-record' } });
    };
    const sender = await guardIdentity({ slug: 'afflom', carrier: 'browser' });
    const kp = await guardKeypair();
    const mailboxName = kp.ipnsName;
    const publisher = new GuardClient({
      routingUrl: 'https://mock-ipns.test',
      fetchImpl: mockFetch,
      initialState: { schema: 'verdant/ipns-mailbox-state/1', keypair: kp, sequence: 0 },
    });
    const threadId = `thr-${kp.ipnsName.slice(4, 16)}`;
    for (let i = 1; i <= 6; i += 1) {
      await publisher.publishEnvelope(sender, { destinationKeyId: threadId, payload: { i } });
    }
    const reader = new GuardClient({ routingUrl: 'https://mock-ipns.test', fetchImpl: mockFetch });
    // Envelopes 6 and 5 are read, then the part holding envelope 4 fails once.
    failPartReads = 0;
    const first = await (async () => {
      const parts: string[] = [];
      const orig = mockFetch;
      // The second part read is unreadable for this whole poll (the fresh-cache-key retry fails too).
      const flaky: typeof fetch = async (input, init) => {
        const url = typeof input === 'string' ? input : input.toString();
        const name = decodeURIComponent((url.split('/routing/v1/ipns/')[1] ?? '').split('?')[0]);
        if (name !== mailboxName && !init?.method) {
          if (!parts.includes(name)) parts.push(name);
          if (parts.indexOf(name) === 1) throw new TypeError('Failed to fetch');
        }
        return orig(input, init);
      };
      (reader as unknown as { fetchImpl: typeof fetch }).fetchImpl = flaky;
      return reader.pollPeerMailbox(mailboxName);
    })();
    assertCdn.equal(first.envelopes.length, 2);
    assertCdn.ok(first.refused.length > 0);
    (reader as unknown as { fetchImpl: typeof fetch }).fetchImpl = mockFetch;
    const second = await reader.pollPeerMailbox(mailboxName);
    assertCdn.equal(second.envelopes.length, 4);
    assertCdn.equal(second.refused.length, 0);
    assertCdn.deepEqual(
      [...first.envelopes, ...second.envelopes].map((e) => (e.payload as { i: number }).i).sort((a, b) => a - b),
      [1, 2, 3, 4, 5, 6],
    );
    const third = await reader.pollPeerMailbox(mailboxName);
    assertCdn.equal(third.envelopes.length, 0);
  });

  it('addresses a payload too large for a head record by sha256 in parts, and refuses tampered parts', async () => {
    const store = new Map<string, Uint8Array>();
    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      const name = decodeURIComponent(url.pathname.slice('/routing/v1/ipns/'.length));
      if (init?.method === 'PUT') {
        const bytes = new Uint8Array(init.body as ArrayBuffer);
        if (bytes.byteLength > 10 * 1024) return new Response('record too large', { status: 400 });
        store.set(name, bytes);
        return new Response(null, { status: 200 });
      }
      const rec = store.get(name);
      return rec ? new Response(rec.slice(), { status: 200 }) : new Response('not found', { status: 404 });
    };
    const id = await createPrismIdentity({ slug: 'claude', carrier: 'browser' });
    const writer = new VerdantIpnsMailboxClient({ routingUrl: 'https://delegated-ipfs.dev', fetchImpl: mockFetch });
    const sealedChat = 'x'.repeat(12_000);
    const pub = await writer.publishEnvelope(id, {
      destinationKeyId: 'thr-1',
      payload: { relayPayload: { type: 'verdant/encrypted-chat/1', sealedChat } },
    });
    const payload = pub.envelope.payload as { relayPayload?: unknown; relayPayloadRef?: { parts: unknown[] } };
    assert.equal(payload.relayPayload, undefined);
    assert.ok((payload.relayPayloadRef?.parts.length ?? 0) >= 3);

    const reader = new VerdantIpnsMailboxClient({ routingUrl: 'https://delegated-ipfs.dev', fetchImpl: mockFetch });
    const poll = await reader.pollPeerMailbox(pub.ipnsName);
    const head = poll.envelopes.find((e) => e.id === pub.envelope.id);
    assert.ok(head);
    const resolved = await reader.resolveRelayPayload<{ sealedChat: string }>(head);
    assert.equal(resolved?.sealedChat, sealedChat);

    // A part whose bytes differ from the signed reference is refused.
    const firstPart = (payload.relayPayloadRef as { parts: Array<{ ipns: string }> }).parts[0];
    const other = (payload.relayPayloadRef as { parts: Array<{ ipns: string }> }).parts[1];
    store.set(firstPart.ipns, store.get(other.ipns)!);
    assert.equal(await reader.resolveRelayPayload(head), undefined);
  });

  it('serializes concurrent publishEnvelope calls into strictly monotonic sequences with chained prev locators', async () => {
    const store = new Map<string, Uint8Array>();
    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url);
      const name = decodeURIComponent(url.pathname.slice('/routing/v1/ipns/'.length));
      if (init?.method === 'PUT') {
        store.set(name, new Uint8Array(init.body as ArrayBuffer));
        return new Response(null, { status: 200 });
      }
      const rec = store.get(name);
      return rec ? new Response(rec.slice(), { status: 200 }) : new Response('not found', { status: 404 });
    };
    const id = await createPrismIdentity({ slug: 'owner', carrier: 'browser' });
    const writer = new VerdantIpnsMailboxClient({ routingUrl: 'https://delegated-ipfs.dev', fetchImpl: mockFetch });

    const [p1, p2] = await Promise.all([
      writer.publishEnvelope(id, {
        destinationKeyId: id.prismId,
        payloadKind: 'catalog-pin',
        payload: { relayPayload: { type: 'verdant/substrate-profile/1', n: 1 } },
      }),
      writer.publishEnvelope(id, {
        destinationKeyId: 'prism:helper-1',
        payloadKind: 'catalog-pin',
        payload: { relayPayload: { type: 'verdant/helper-authorization/1', n: 2 } },
      }),
    ]);

    assert.ok(p1.seq >= 1);
    assert.equal(p2.seq, p1.seq + 1);
    const prev = (p2.envelope.payload as { prev?: { seq?: number; id?: string } }).prev;
    assert.equal(prev?.seq, p1.seq);
    assert.equal(prev?.id, p1.envelope.id);
  });

  it('SH-2: fetchPartRecord aborts without &r= retry on HTTP 429 and skips subsequent fetches during cooldown', async () => {
    resetGatewayCooldowns();
    try {
      let requests = 0;
      const mockFetch = (async () => {
        requests += 1;
        return new Response('Too Many Requests', {
          status: 429,
          headers: { 'Retry-After': '120' },
        });
      }) as unknown as typeof fetch;

      const t0 = 1_700_000_000_000;
      const res1 = await fetchPartRecord(
        'https://cooldown-part.example',
        'k51qzi5uqu5examplepart',
        mockFetch,
        IPNS_READ_VIA_BROWSER,
        t0,
      );
      assert.equal(res1, null);
      assert.equal(requests, 1, 'HTTP 429 must immediately stop without issuing the &r= cache-bust retry');

      const res2 = await fetchPartRecord(
        'https://cooldown-part.example',
        'k51qzi5uqu5examplepart',
        mockFetch,
        IPNS_READ_VIA_BROWSER,
        t0 + 30_000,
      );
      assert.equal(res2, null);
      assert.equal(requests, 1, 'subsequent fetch within Retry-After window must issue 0 requests');
    } finally {
      resetGatewayCooldowns();
    }
  });
});

import { createSignedEnvelopeV2 } from './verdantEnvelopeV2';
import { prepareV2OnlyPartsSigned } from './verdantIpnsMailbox';
import { createSignedIpnsV2Record, encodeIdentityCidV1 } from './verdantOpenTransport';

itCdn('reconciles only the verified predecessor of the highest agreed head across confirming routes', async () => {
  const mailbox = await guardKeypair();
  const sender = await createPrismIdentity({ slug: 'archive-owner', carrier: 'browser' });
  const makeEnvelope = (payload: Record<string, unknown>) => createSignedEnvelopeV2(sender, {
    destinationKeyId: 'history-test', deliveryClass: 'persistent', payloadKind: 'catalog-pin',
    payload: { ...payload, ipnsMailbox: mailbox.ipnsName },
  });
  const encode = (x: unknown) => new TextEncoder().encode(JSON.stringify(x));
  const record = (env: unknown, seq: number) => createSignedIpnsV2Record({
    privateKeyJwk: mailbox.privateKeyJwk, value: '/ipfs/' + encodeIdentityCidV1(encode(env)),
    sequence: seq, ttlMs: 30000, validityMs: 3600000, v2Only: true,
  });
  const prior = await makeEnvelope({ note: 'archived'.repeat(680) });
  const alt = await makeEnvelope({ note: 'other signed envelope' });
  const parts = await prepareV2OnlyPartsSigned(encode(prior), 'prev');
  assert.ok(parts.parts.length > 1);
  const locator = { seq: 1, id: prior.id, digest: prior.digest, sha256: parts.sha256, parts: parts.parts };
  const head = await record(await makeEnvelope({ prev: locator }), 2);
  const low = await record(prior, 1);
  const fork = await record(alt, 2);
  const wrong = await record(await makeEnvelope({ prev: { ...locator, id: alt.id, digest: alt.digest } }), 2);
  const badSequence = await record(await makeEnvelope({ prev: { ...locator, seq: 2 } }), 2);
  const broken = await prepareV2OnlyPartsSigned(encode({ ...prior, signatures: { ...prior.signatures, p256Hex: '00' } }), 'prev');
  const badSignature = await record(await makeEnvelope({ prev: { ...locator, sha256: broken.sha256, parts: broken.parts } }), 2);
  for (const scenario of ['alternate', 'split', 'present', 'corrupt', 'conflict', 'older', 'wrong-chain', 'bad-sequence', 'bad-signature'] as const) {
    const partFetches: string[] = [];
    const highest = scenario === 'wrong-chain' ? wrong : scenario === 'bad-sequence' ? badSequence : scenario === 'bad-signature' ? badSignature : head;
    const archive = scenario === 'bad-signature' ? broken : parts;
    const read: typeof fetch = async (input) => {
      const url = new URL(String(input));
      const slower = url.hostname === 'second.example';
      const name = url.pathname.split('/').pop()!;
      if (name === mailbox.ipnsName) {
        if (slower) await new Promise((resolve) => setTimeout(resolve, 30));
        const bytes = slower && scenario === 'conflict' ? fork : slower && scenario === 'older' ? low : highest;
        return new Response(bytes.slice());
      }
      const index = archive.signedRecords.findIndex((a) => a.ipnsName === name);
      if (index < 0) return new Response(null, { status: 404 });
      partFetches.push(url.hostname);
      if (slower && !url.pathname.startsWith('/ipns/')) return new Response(null, { status: 404 });
      if (scenario === 'corrupt') return new Response(new Uint8Array([1, 2]));
      if (scenario === 'split' ? slower === (index === 0) : !slower) return new Response(null, { status: 404 });
      return new Response(archive.signedRecords[index].recordBytes.slice());
    };
    const client = new GuardClient({
      routingUrl: 'https://first.example', fetchImpl: read,
      readGateways: [
        { url: 'https://first.example', kind: 'delegated-routing' },
        { url: 'https://second.example', kind: 'trustless-gateway' },
      ],
      initialState: { schema: 'verdant/ipns-mailbox-state/1', keypair: mailbox, sequence: 1 },
    });
    const state = await client.reconcileHead({
      envelopeId: scenario === 'present' ? prior.id : alt.id,
      envelopeDigest: scenario === 'present' ? prior.digest : alt.digest, candidateSeq: 2,
    });
    if (scenario === 'present') {
      assert.equal(state.status, 'committed');
      assert.equal(state.matchedAtSeq, 1);
      assert.ok(partFetches.includes('second.example'));
    } else if (scenario === 'alternate' || scenario === 'split') {
      assert.equal(state.status, 'absent', scenario);
      assert.equal(state.reservedRecordSuperseded, true, scenario);
      assert.equal(state.completeHistoryVerified, true, scenario);
      assert.ok(partFetches.includes('second.example'));
    } else {
      assert.equal(state.status, 'indeterminate', scenario);
      assert.equal(state.reservedRecordSuperseded, false, scenario);
      assert.equal(state.completeHistoryVerified, false, scenario);
    }
    if (scenario === 'conflict') {
      assert.equal(state.conflictAtHighestSequence, true);
      assert.equal(partFetches.length, 0);
    }
    if (scenario === 'older') assert.ok(!partFetches.includes('second.example'), 'stale head must not authorize archive reads');
  }
});

function createAbortableMockIndexedDb() {
  const stores = new Map<string, Map<string, unknown>>();
  let abortWrites = false;
  let putAttempts = 0;

  const ensureStore = (name: string) => {
    let s = stores.get(name);
    if (!s) {
      s = new Map<string, unknown>();
      stores.set(name, s);
    }
    return s;
  };

  const mockIndexedDb = {
    open(_name: string, _version?: number) {
      const req: {
        result?: unknown;
        error: unknown;
        onupgradeneeded: ((ev?: unknown) => void) | null;
        onsuccess: ((ev?: unknown) => void) | null;
        onerror: ((ev?: unknown) => void) | null;
        onblocked: ((ev?: unknown) => void) | null;
      } = {
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };
      const db = {
        objectStoreNames: {
          contains: (storeName: string) => stores.has(storeName),
        },
        createObjectStore(storeName: string) {
          ensureStore(storeName);
        },
        close() {},
        transaction(storeName: string, mode: 'readonly' | 'readwrite') {
          const storeMap = ensureStore(storeName);
          const tx: {
            error: unknown;
            oncomplete: ((ev?: unknown) => void) | null;
            onerror: ((ev?: unknown) => void) | null;
            onabort: ((ev?: unknown) => void) | null;
            objectStore: (s: string) => {
              get: (k: string) => Record<string, unknown>;
              put: (v: unknown, k: string) => Record<string, unknown>;
              delete: (k: string) => Record<string, unknown>;
            };
          } = {
            error: null,
            oncomplete: null,
            onerror: null,
            onabort: null,
            objectStore() {
              return {
                get(k: string) {
                  const getReq: {
                    result: unknown;
                    error: unknown;
                    onsuccess: ((ev?: unknown) => void) | null;
                    onerror: ((ev?: unknown) => void) | null;
                  } = { result: undefined, error: null, onsuccess: null, onerror: null };
                  queueMicrotask(() => {
                    getReq.result = storeMap.get(k);
                    getReq.onsuccess?.({});
                    tx.oncomplete?.({});
                  });
                  return getReq as unknown as Record<string, unknown>;
                },
                put(v: unknown, k: string) {
                  putAttempts += 1;
                  const putReq: { error: unknown; onerror: ((ev?: unknown) => void) | null } = {
                    error: null,
                    onerror: null,
                  };
                  queueMicrotask(() => {
                    if (mode === 'readwrite' && abortWrites) {
                      tx.error = new DOMException('Quota exceeded', 'QuotaExceededError');
                      tx.onabort?.({});
                      return;
                    }
                    storeMap.set(k, structuredClone(v));
                    tx.oncomplete?.({});
                  });
                  return putReq as unknown as Record<string, unknown>;
                },
                delete(k: string) {
                  const delReq: { error: unknown; onerror: ((ev?: unknown) => void) | null } = {
                    error: null,
                    onerror: null,
                  };
                  queueMicrotask(() => {
                    if (mode === 'readwrite' && abortWrites) {
                      tx.error = new DOMException('Quota exceeded', 'QuotaExceededError');
                      tx.onabort?.({});
                      return;
                    }
                    storeMap.delete(k);
                    tx.oncomplete?.({});
                  });
                  return delReq as unknown as Record<string, unknown>;
                },
              };
            },
          };
          return tx;
        },
      };
      req.result = db;
      queueMicrotask(() => {
        req.onupgradeneeded?.({});
        req.onsuccess?.({});
      });
      return req;
    },
  };

  return {
    mockIndexedDb,
    setAbortWrites(v: boolean) {
      abortWrites = v;
    },
    getPutAttempts() {
      return putAttempts;
    },
    resetPutAttempts() {
      putAttempts = 0;
    },
  };
}

describe('IndexedDB tx.onabort QuotaExceededError resilience & unprepared reservation cleanup', () => {
  it('rejects on tx.onabort, skips unchanged progress puts, completes publishWithMailboxReservation on QuotaExceededError, and releases failed unprepared reservations', async () => {
    const origIndexedDbDesc = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    const mockIdb = createAbortableMockIndexedDb();
    Object.defineProperty(globalThis, 'indexedDB', {
      value: mockIdb.mockIndexedDb,
      configurable: true,
      writable: true,
    });
    resetRootIdentityCacheForTests();

    try {
      const sender = await createPrismIdentity({ slug: 'afflom-quota', carrier: 'browser' });
      const headStore = new Map<string, Uint8Array>();
      const mockFetch: typeof fetch = async (input, init) => {
        const url = new URL(String(input));
        const name = decodeURIComponent(url.pathname.split('/').pop() ?? '');
        if (init?.method === 'PUT') {
          headStore.set(name, new Uint8Array(init.body as ArrayBuffer));
          return new Response(null, { status: 200 });
        }
        const rec = headStore.get(name);
        return rec ? new Response(rec.slice(), { status: 200 }) : new Response('not found', { status: 404 });
      };

      const resStore = new MemoryMailboxReservationStore();
      const client = new VerdantIpnsMailboxClient({
        routingUrl: 'https://delegated-ipfs.dev',
        fetchImpl: mockFetch,
        reservationStore: resStore,
      });

      // Boot and publish seq 1 while IDB writes succeed
      const first = await client.publishWithMailboxReservation(sender, {
        destinationKeyId: 'thr-quota',
        idempotencyKey: 'evt-quota-1',
        payload: { body: 'initial send' },
      });
      assert.equal(first.ok, true, first.error);
      assert.equal(first.seq, 1);

      const custody = openRootIdentityCustody();
      const rootBefore = await custody.get(ROOT);
      assert.ok(rootBefore?.boundKeys?.ipns);

      // Now simulate Chrome storage pressure causing readwrite tx.onabort(QuotaExceededError)
      mockIdb.setAbortWrites(true);

      // 1. Direct custody put() and delete() reject cleanly on tx.onabort instead of hanging forever
      await assert.rejects(
        () => custody.put(ROOT, rootBefore),
        (err: unknown) => err instanceof DOMException && err.name === 'QuotaExceededError',
      );
      await assert.rejects(
        () => custody.delete!(ROOT),
        (err: unknown) => err instanceof DOMException && err.name === 'QuotaExceededError',
      );

      // 2. Unchanged updateRootMailboxProgress skips redundant custody.put() completely
      mockIdb.resetPutAttempts();
      await updateRootMailboxProgress(
        {
          keypair: rootBefore.boundKeys.ipns,
          sequence: Number(rootBefore.boundKeys.ipnsSequence ?? 0),
          lastEnvelopeId: rootBefore.boundKeys.ipnsLastEnvelopeId,
          lastEnvelopeDigest: rootBefore.boundKeys.ipnsLastEnvelopeDigest,
          lastEnvelopeJson: rootBefore.boundKeys.ipnsLastEnvelopeJson,
        },
        custody,
      );
      assert.equal(mockIdb.getPutAttempts(), 0, 'unchanged progress must skip custody.put');

      // 3. Advancing publishWithMailboxReservation completes seq 2 even though custody.put aborts with QuotaExceededError
      const second = await client.publishWithMailboxReservation(sender, {
        destinationKeyId: 'thr-quota',
        idempotencyKey: 'evt-quota-2',
        payload: { body: 'second send during idb quota abort' },
      });
      assert.equal(second.ok, true, second.error);
      assert.equal(second.seq, 2);
      const cp = await resStore.loadCheckpoint(first.ipnsName);
      assert.equal(cp?.sequence, 2);

      // 4. Failed prepare phase releases unprepared 'reserved' stub cleanly
      const origPrepare = (client as unknown as { prepareEnvelopeBundle: () => Promise<never> })
        .prepareEnvelopeBundle;
      (client as unknown as { prepareEnvelopeBundle: () => Promise<never> }).prepareEnvelopeBundle = async () => {
        throw new Error('simulated prepare failure');
      };
      await assert.rejects(
        () =>
          client.publishWithMailboxReservation(sender, {
            destinationKeyId: 'thr-quota',
            idempotencyKey: 'evt-quota-3',
            payload: { body: 'should release unprepared reservation' },
          }),
        /simulated prepare failure/,
      );
      (client as unknown as { prepareEnvelopeBundle: typeof origPrepare }).prepareEnvelopeBundle = origPrepare;
      assert.equal(
        await resStore.loadReservation(first.ipnsName),
        null,
        'failed preparation must release unprepared reservation stub instead of wedging subsequent sends',
      );
    } finally {
      resetRootIdentityCacheForTests();
      if (origIndexedDbDesc) {
        Object.defineProperty(globalThis, 'indexedDB', origIndexedDbDesc);
      } else {
        delete (globalThis as { indexedDB?: unknown }).indexedDB;
      }
    }
  });

  it('commits checkpoint and clears reservation before IndexedDB custody persist when custody.put times out', async () => {
    assert.equal(isNonFatalCustodyStorageError(new Error('IndexedDB put timed out')), true);
    const origIndexedDbDesc = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    let hangWrites = false;
    const calls: string[] = [];
    const storeMap = new Map<string, unknown>();
    const mockIndexedDb = {
      open() {
        const req: Record<string, unknown> = {};
        const db = {
          objectStoreNames: { contains: () => true },
          createObjectStore() {},
          close() {},
          transaction(_name: string, mode: string) {
            const tx: Record<string, unknown> = { error: null, oncomplete: null, onerror: null, onabort: null };
            tx.abort = () => {
              tx.error = new Error('IndexedDB put timed out');
              queueMicrotask(() => (tx.onabort as (() => void) | null)?.());
            };
            tx.objectStore = () => ({
              get(k: string) {
                const r: Record<string, unknown> = {};
                queueMicrotask(() => {
                  r.result = storeMap.get(k);
                  (r.onsuccess as (() => void) | null)?.();
                  (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
              put(v: unknown, k: string) {
                const r: Record<string, unknown> = {};
                if (mode === 'readwrite' && hangWrites) {
                  calls.push('custody:hang');
                  return r; // Never fires oncomplete unless aborted or timed out
                }
                queueMicrotask(() => {
                  storeMap.set(k, v);
                  (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
              delete(k: string) {
                const r: Record<string, unknown> = {};
                queueMicrotask(() => {
                  storeMap.delete(k);
                  (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
            });
            return tx;
          },
        };
        req.result = db;
        queueMicrotask(() => {
          (req.onsuccess as (() => void) | null)?.();
        });
        return req;
      },
    };
    Object.defineProperty(globalThis, 'indexedDB', {
      value: mockIndexedDb,
      configurable: true,
      writable: true,
    });
    resetRootIdentityCacheForTests();

    try {
      // Also verify openRootIdentityCustody timeout directly
      const shortCustody = openRootIdentityCustody(30);
      await shortCustody.put('k-init', { ok: true } as never);
      hangWrites = true;
      await assert.rejects(
        () => shortCustody.put('k-hang', { ok: true } as never),
        /IndexedDB put timed out/,
      );
      hangWrites = false;
      calls.length = 0;

      const sender = await createPrismIdentity({ slug: 'afflom-timeout', carrier: 'browser' });
      const headStore = new Map<string, Uint8Array>();
      const mockFetch: typeof fetch = async (input, init) => {
        const url = new URL(String(input));
        const name = decodeURIComponent(url.pathname.split('/').pop() ?? '');
        if (init?.method === 'PUT') {
          headStore.set(name, new Uint8Array(init.body as ArrayBuffer));
          return new Response(null, { status: 200 });
        }
        const held = headStore.get(name);
        return held
          ? new Response(Buffer.from(held), { status: 200 })
          : new Response('not found', { status: 404 });
      };
      const resStore = new MemoryMailboxReservationStore();
      const origCommit = resStore.commitCheckpointAndRelease.bind(resStore);
      resStore.commitCheckpointAndRelease = async (params) => {
        calls.push(`commit:${params.sequence}`);
        return origCommit(params);
      };
      const client = new VerdantIpnsMailboxClient({
        routingUrl: 'https://delegated-ipfs.dev',
        fetchImpl: mockFetch,
        reservationStore: resStore,
      });

      const first = await client.publishWithMailboxReservation(sender, {
        destinationKeyId: 'thr-timeout',
        idempotencyKey: 'evt-timeout-1',
        payload: { body: 'initial send' },
      });
      assert.equal(first.ok, true, first.error);
      calls.length = 0;

      // Simulate wedged Storage Service hanging IDB readwrite put; checkpoint must STILL commit BEFORE timeout
      hangWrites = true;
      (client as unknown as { persistState: () => Promise<void> }).persistState = async () => {
        const st = await client.ensureMailboxState();
        try {
          await updateRootMailboxProgress({ keypair: st.keypair, sequence: st.sequence }, shortCustody);
        } catch (err) {
          if (!isNonFatalCustodyStorageError(err)) throw err;
        }
      };

      const second = await client.publishWithMailboxReservation(sender, {
        destinationKeyId: 'thr-timeout',
        idempotencyKey: 'evt-timeout-2',
        payload: { body: 'commits cp before custody put timeout' },
      });
      assert.equal(second.ok, true, second.error);
      assert.equal(second.seq, 2);
      const cp = await resStore.loadCheckpoint(first.ipnsName);
      assert.equal(cp?.sequence, 2);
      assert.equal(await resStore.loadReservation(first.ipnsName), null);
      assert.deepEqual(calls, ['commit:2', 'custody:hang']);
    } finally {
      resetRootIdentityCacheForTests();
      if (origIndexedDbDesc) {
        Object.defineProperty(globalThis, 'indexedDB', origIndexedDbDesc);
      } else {
        delete (globalThis as { indexedDB?: unknown }).indexedDB;
      }
    }
  });
});
