import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { VerdantIpnsMailboxClient } from './verdantIpnsMailbox';
import { createEd25519IpnsKeypair } from './verdantOpenTransport';
import { sealChatPayload } from './verdantEncryptedChat';
import { createPrismIdentity, type PrismInstanceIdentity } from './stitchKernelCustody';
import { blake3Digest, canonicalJson } from './studioGeneratorCatalog';
import {
  VerdantStitchSyncClient,
  threadRecordRefusal,
  type StitchRelayPayload,
  type StitchThread,
  type StitchThreadEvent,
} from './verdantStitchSync';

import { createSignedEnvelopeV2, verifyEnvelopeV2, type VerdantEnvelopeV2 } from './verdantEnvelopeV2';
import { openChatPayload } from './verdantEncryptedChat';
import { foldStewardship, signedByKeys, STEWARD_BOOTSTRAP_SCHEMA, STEWARD_THRESHOLD_SCHEMA } from './verdantStewardship';

const te = new TextEncoder();

function toHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function signTestEvent(
  identity: PrismInstanceIdentity,
  params: {
    readonly threadId: string;
    readonly body: string;
    readonly senderPrismId?: string;
    readonly senderKind?: 'human' | 'agent';
    readonly mlsEpoch?: number;
    readonly at?: string;
    readonly kind?: StitchThreadEvent['kind'];
    readonly data?: StitchThreadEvent['data'];
  },
): Promise<StitchThreadEvent> {
  const unsigned = {
    schema: 'verdant/thread-event/1' as const,
    threadId: params.threadId,
    kind: params.kind ?? 'message' as const,
    at: params.at ?? new Date().toISOString(),
    senderPrismId: params.senderPrismId ?? identity.prismId,
    senderKind: params.senderKind ?? 'human',
    mlsEpoch: params.mlsEpoch ?? 1,
    body: params.body,
    ...(params.data ? { data: params.data } : {}),
  };
  const digest = blake3Digest(canonicalJson(unsigned));
  const key = await crypto.subtle.importKey(
    'jwk',
    identity.privateKeyJwk!,
    { name: 'ECDSA', namedCurve: 'P-256' },
    false,
    ['sign'],
  );
  const sig = await crypto.subtle.sign(
    { name: 'ECDSA', hash: 'SHA-256' },
    key,
    te.encode(canonicalJson({ ...unsigned, digest })),
  );
  return {
    ...unsigned,
    id: `evt-${digest.slice(7, 19)}`,
    digest,
    signatureHex: toHex(new Uint8Array(sig)),
    publicKeyJwk: identity.publicKeyJwk,
  };
}

describe('VerdantStitchSyncClient cryptographic & membership verification', () => {
  it('accepts validly signed member events and explicitly refuses tampered, forged, spoofed-key, and non-member events', async () => {
    const alice = await createPrismIdentity({ slug: 'alice', carrier: 'browser' });
    const claude = await createPrismIdentity({ slug: 'claude', carrier: 'browser' });
    const mallory = await createPrismIdentity({ slug: 'mallory', carrier: 'browser' });

    const client = new VerdantStitchSyncClient();

    // Register presence to pin Alice's P-256 key
    await client.ingestRelayMessage({
      type: 'verdant/identity-presence/1',
      handle: 'alice',
      device: {
        prismId: alice.prismId,
        role: 'human',
        label: 'Alice',
        publicKeyJwk: alice.publicKeyJwk,
      },
    });

    const thread: StitchThread = {
      schema: 'verdant/universal-thread/1',
      id: 'thr-security-test',
      title: 'Security Audit Thread',
      cardinality: 'dyadic',
      mlsEpoch: 1,
      participants: [
        { prismId: alice.prismId, kind: 'human', label: 'Alice' },
        { prismId: claude.prismId, kind: 'agent', label: 'Claude' },
      ],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    await client.ingestRelayMessage({ type: 'verdant/thread-created/1', thread });

    // 1. Valid signed event from Alice -> ACCEPTED
    const validEv = await signTestEvent(alice, {
      threadId: thread.id,
      body: 'Legitimate signed message',
    });
    const resValid = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: validEv,
    });
    assert.equal(resValid.accepted, true);
    assert.equal(client.getSnapshot().eventsByThread[thread.id]?.length, 1);

    // 2. Tampered body (BLAKE3 digest mismatch) -> REFUSED
    const tampered: StitchThreadEvent = { ...validEv, body: 'Tampered body!' };
    const resTampered = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: tampered,
    });
    assert.equal(resTampered.accepted, false);
    assert.match(resTampered.reason ?? '', /digest mismatch/i);

    // 3. Forged / corrupted ECDSA P-256 signature -> REFUSED
    const forgedSig: StitchThreadEvent = {
      ...validEv,
      signatureHex: 'ff'.repeat(64),
    };
    const resForged = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: forgedSig,
    });
    assert.equal(resForged.accepted, false);
    assert.match(resForged.reason ?? '', /invalid ECDSA P-256 signature/i);

    // 4. Key impersonation: Mallory signs validly with HER key while claiming Alice's pinned prismId -> REFUSED
    const impersonated = await signTestEvent(mallory, {
      threadId: thread.id,
      senderPrismId: alice.prismId,
      body: 'Pretending to be Alice',
    });
    const resImpersonated = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: impersonated,
    });
    assert.equal(resImpersonated.accepted, false);
    assert.match(resImpersonated.reason ?? '', /public key mismatch/i);

    // 5. Non-member: Mallory signs validly as herself, but she is NOT in thread.participants -> REFUSED
    const outsider = await signTestEvent(mallory, {
      threadId: thread.id,
      body: 'Uninvited outsider message',
    });
    const resOutsider = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: outsider,
    });
    assert.equal(resOutsider.accepted, false);
    assert.match(resOutsider.reason ?? '', /not a member/i);

    // Still only the 1 legitimate message in the thread, and all 4 attacks recorded in refusedCount!
    assert.equal(client.getSnapshot().eventsByThread[thread.id]?.length, 1);
    assert.equal(client.getSnapshot().refusedCount, 4);

    // 6. Membership upgrade (epoch 2): adding Mallory allows her validly signed message; removing revokes it
    await client.ingestRelayMessage({
      type: 'verdant/thread-updated/1',
      thread: {
        ...thread,
        cardinality: 'multi-party',
        mlsEpoch: 2,
        participants: [
          ...thread.participants,
          { prismId: mallory.prismId, kind: 'human', label: 'Mallory' },
        ],
        updatedAt: new Date(Date.now() + 1000).toISOString(),
      },
    });
    const invitedEv = await signTestEvent(mallory, {
      threadId: thread.id,
      mlsEpoch: 2,
      body: 'Now an invited member',
    });
    const resInvited = await client.ingestRelayMessage({
      type: 'verdant/thread-event/1',
      event: invitedEv,
    });
    assert.equal(resInvited.accepted, true);
    assert.equal(client.getSnapshot().eventsByThread[thread.id]?.length, 2);
  });
});

describe('VerdantStitchSyncClient live updates', () => {
  it('reopening the relay event stream never stops the IPNS mailbox poll', async () => {
    const g = globalThis as Record<string, unknown>;
    const saved = { window: g.window, EventSource: g.EventSource, fetch: g.fetch };
    g.window = { location: { hash: '' }, addEventListener: () => {} };
    g.EventSource = class {
      static CLOSED = 2;
      readyState = 0;
      addEventListener(): void {}
      close(): void {}
    };
    g.fetch = async () => new Response('offline', { status: 503 });
    const client = new VerdantStitchSyncClient();
    try {
      const c = client as unknown as {
        startIpnsPolling(): void;
        openEventStream(cfg: unknown, id: unknown, full: boolean): void;
      };
      c.startIpnsPolling();
      assert.equal(client.isIpnsPolling(), true);
      c.openEventStream({ relayUrl: 'https://relay.invalid', syncTopic: 't' }, {}, true);
      assert.equal(client.isIpnsPolling(), true);
      client.disconnect();
      assert.equal(client.isIpnsPolling(), false);
    } finally {
      client.disconnect();
      g.window = saved.window;
      g.EventSource = saved.EventSource;
      g.fetch = saved.fetch;
    }
  });

  it('GOV-1: human admission delivers the original signed governance history to a new browser', async () => {
    async function browser(slug: string) {
      const identity = await createPrismIdentity({ slug, carrier: 'browser' });
      const pair = await crypto.subtle.generateKey({ name: 'X25519' }, true, ['deriveBits']) as CryptoKeyPair;
      const hpke = await crypto.subtle.exportKey('jwk', pair.privateKey);
      const client = new VerdantStitchSyncClient();
      const state = client as unknown as {
        identity: PrismInstanceIdentity; bootedRoot: unknown; activeConfig: unknown; ipnsMailbox: unknown;
        eventsMap: Map<string, StitchThreadEvent[]>; peerProfilesMap: Map<string, unknown>;
        revokedHelpersMap: Map<string, unknown>; retryingHeldPayloads: boolean; retryHeldThreadPayloads(): Promise<void>;
      };
      state.identity = identity;
      state.bootedRoot = { linked: [identity.prismId], keys: { hpke } };
      return { client, state, identity, hpke };
    }
    const [owner, root, newcomer, outsider] = await Promise.all(['owner', 'root', 'newcomer', 'outsider'].map(browser));
    const pid = (p: typeof owner) => p.identity.prismId;
    const human = (p: typeof owner) => ({ prismId: pid(p), kind: 'human' as const });
    const room: StitchThread = {
      schema: 'verdant/universal-thread/1', id: 'thr-real-governance', title: 'Release routing', mlsEpoch: 1,
      cardinality: 'dyadic', participants: [human(owner), human(root)], createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    const admitted: StitchThread = { ...room, cardinality: 'multi-party', mlsEpoch: 2,
      participants: [...room.participants, human(newcomer)] };
    const history = async (threadId: string, schema: string, body: string) => signTestEvent(root.identity, {
      threadId, body, kind: 'frame-update', at: schema === STEWARD_BOOTSTRAP_SCHEMA ? '2026-01-01T00:00:00Z' : '2026-01-01T00:01:00Z',
      data: schema === STEWARD_BOOTSTRAP_SCHEMA
        ? { schema, contexts: ['releases'] } : { schema, context: 'releases', threshold: 2 },
    });
    const bootstrap = await history(room.id, STEWARD_BOOTSTRAP_SCHEMA, 'original trusted declaration');
    const threshold = await history(room.id, STEWARD_THRESHOLD_SCHEMA, 'quorum');
    await owner.client.ingestRelayMessage({ type: 'verdant/thread-created/1', thread: room });
    for (const event of [bootstrap, threshold]) {
      assert.equal((await owner.client.ingestRelayMessage({ type: 'verdant/thread-event/1', event })).accepted, true);
    }
    const foreign = await history('thr-unrelated', STEWARD_BOOTSTRAP_SCHEMA, 'foreign governance');
    const ordinary = await signTestEvent(owner.identity, { threadId: room.id, body: 'private old conversation' });
    const forged = { ...await history(room.id, STEWARD_BOOTSTRAP_SCHEMA, 'forged'), signatureHex: '00'.repeat(64) };
    owner.state.eventsMap.get(room.id)!.push(foreign, ordinary, forged, bootstrap);
    owner.state.peerProfilesMap.set(pid(root), { hpkePublicKey: root.hpke.x });

    async function drainOwnerOutbox() {
      while (owner.state.retryingHeldPayloads) await new Promise<void>(resolve => setImmediate(resolve));
      await owner.state.retryHeldThreadPayloads();
    }
    const wire: VerdantEnvelopeV2[] = [];
    owner.state.ipnsMailbox = {
      publishEnvelope: async (id: PrismInstanceIdentity, msg: Omit<Parameters<typeof createSignedEnvelopeV2>[1], 'deliveryClass'>) => {
        const envelope = await createSignedEnvelopeV2(id, { ...msg, deliveryClass: 'persistent' });
        wire.push(envelope);
        return { envelope, seq: wire.length };
      },
    };
    const sealed = (i: number) => (wire[i]!.payload.relayPayload as StitchRelayPayload).sealedChat!;
    const opened = (i: number, recipient: typeof owner) => openChatPayload<StitchRelayPayload>({
      sealed: sealed(i), recipientPrismIds: [pid(recipient)], hpkePrivateJwk: recipient.hpke,
    });
    assert.equal((await owner.client.updateThread(admitted)).ok, true);
    assert.equal(wire.length, 1);
    assert.deepEqual(Object.keys(sealed(0).recipients).sort(), [pid(owner), pid(root)].sort());
    assert.equal(await opened(0, newcomer), null);
    assert.doesNotMatch(JSON.stringify(wire[0]), /original trusted declaration|private old conversation|foreign governance/);
    assert.deepEqual(owner.client.getSnapshot().heldDrafts[0]?.waitingFor, [pid(newcomer)]);
    await drainOwnerOutbox();
    owner.state.peerProfilesMap.set(pid(newcomer), { hpkePublicKey: newcomer.hpke.x });
    await drainOwnerOutbox();
    assert.equal(wire.length, 2);
    assert.equal(wire[1]!.payloadKind, 'mls-ciphertext');
    assert.deepEqual(Object.keys(sealed(1).recipients).sort(), admitted.participants.map(p => p.prismId).sort());
    assert.equal(await opened(1, outsider), null);
    const admission = await opened(1, newcomer);
    assert.equal(admission?.type, 'verdant/thread-updated/1');
    assert.deepEqual(admission?.governanceEvents, [bootstrap, threshold]);

    // Only the mailbox carrier is a fixture. Verify the outer P-256 signature, then use the new
    // browser's ordinary polling, HPKE, roster admission, event verification and stewardship fold.
    newcomer.state.activeConfig = { ipnsPeerMailboxes: ['k51ownermailbox'] };
    newcomer.state.ipnsMailbox = {
      getLocalIpnsName: () => null,
      pollPeerMailbox: async () => {
        const key = owner.identity.publicKeyJwk;
        const verified = await verifyEnvelopeV2(wire[1], {
          knownKeyThumbprints: new Map([[pid(owner), `${key.x}.${key.y}`]]), requireKnownKey: true,
        });
        assert.ok(verified.ok);
        return { headSeq: 2, envelopes: [verified.envelope] };
      },
    };
    assert.equal(await newcomer.client.pollIpnsMailboxesNow(), 3);
    const snap = newcomer.client.getSnapshot();
    assert.deepEqual(snap.threads.find(t => t.id === room.id)?.participants, admitted.participants);
    const received = snap.eventsByThread[room.id]!;
    assert.deepEqual(received, [bootstrap, threshold]);
    const stewardship = foldStewardship(received, signedByKeys([{ publicKeyXY: [root.identity.publicKeyJwk.x!, root.identity.publicKeyJwk.y!] }]));
    assert.equal(stewardship.thresholds.releases, 2);
    assert.deepEqual(stewardship.grants.map(g => g.subject), [pid(root)]);

    assert.equal((await owner.client.updateThread({ ...admitted, title: 'Renamed' })).ok, true);
    assert.equal((await opened(2, newcomer))?.governanceEvents, undefined, 'renames do not rebroadcast history');
    const extended: StitchThread = { ...admitted, mlsEpoch: 3, participants: [...admitted.participants, human(outsider)] };
    assert.equal((await owner.client.updateThread(extended)).ok, true);
    assert.deepEqual(owner.client.getSnapshot().heldDrafts[0]?.waitingFor, [pid(outsider)]);
    await drainOwnerOutbox();
    const revoked = { ...extended, mlsEpoch: 4, participants: admitted.participants };
    assert.equal((await owner.client.updateThread(revoked)).ok, true);
    owner.state.peerProfilesMap.set(pid(outsider), { hpkePublicKey: outsider.hpke.x });
    await drainOwnerOutbox();
    assert.equal(wire.length, 5, 'the superseded admission never reseals to the removed member');
    assert.ok(owner.client.getSnapshot().heldDrafts[0]?.needsReview);
    owner.state.revokedHelpersMap.set(pid(outsider), {});
    const denied = await owner.client.updateThread({ ...extended, mlsEpoch: 5 });
    assert.match(denied.error ?? '', /ERR_REVOKED_MEMBER_READMISSION/);
    assert.equal(wire.length, 5);
  });

  it('scopes governanceEvents to newly admitted members so large-room admissions fit IPNS head limits', async () => {
    async function mkBrowser(slug: string) {
      const identity = await createPrismIdentity({ slug, carrier: 'browser' });
      const pair = await crypto.subtle.generateKey({ name: 'X25519' }, true, ['deriveBits']) as CryptoKeyPair;
      const hpke = await crypto.subtle.exportKey('jwk', pair.privateKey);
      return { identity, hpke, pid: identity.prismId };
    }
    const members = await Promise.all(
      Array.from({ length: 10 }, (_, i) => mkBrowser(`member-${i}`)),
    );
    const owner = members[0]!;
    const root = members[1]!;
    const existing9 = members.slice(0, 9);
    const newcomer = members[9]!;

    const client = new VerdantStitchSyncClient();
    const state = client as unknown as {
      identity: PrismInstanceIdentity;
      bootedRoot: unknown;
      ipnsMailbox: unknown;
      eventsMap: Map<string, StitchThreadEvent[]>;
      peerProfilesMap: Map<string, unknown>;
    };
    state.identity = owner.identity;
    state.bootedRoot = { linked: [owner.pid], keys: { hpke: owner.hpke } };

    const room: StitchThread = {
      schema: 'verdant/universal-thread/1',
      id: 'thr-large-gov-admission',
      title: 'VerdantUI Space',
      cardinality: 'multi-party',
      mlsEpoch: 18,
      participants: existing9.map((m) => ({ prismId: m.pid, kind: 'human' as const, label: m.pid })),
      createdAt: '2026-01-01T00:00:00Z',
      updatedAt: '2026-01-01T00:00:00Z',
    };
    await client.ingestRelayMessage({ type: 'verdant/thread-created/1', thread: room });

    for (const m of members.slice(1)) {
      state.peerProfilesMap.set(m.pid, { hpkePublicKey: m.hpke.x });
    }

    // Populate 24 valid signed governance events (~22 KB raw JSON total, matching live room scale).
    const govEvents: StitchThreadEvent[] = [];
    for (let i = 0; i < 24; i += 1) {
      const isBootstrap = i === 0;
      const sec = String(i).padStart(2, '0');
      const ev = await signTestEvent(root.identity, {
        threadId: room.id,
        kind: 'frame-update',
        at: `2026-01-01T00:00:${sec}Z`,
        body: isBootstrap
          ? `Steward bootstrap governance declaration #${i} for ${room.id} (${'x'.repeat(240)})`
          : `Steward threshold governance record #${i} for ${room.id} (${'y'.repeat(240)})`,
        data: isBootstrap
          ? { schema: STEWARD_BOOTSTRAP_SCHEMA, contexts: ['releases'] }
          : { schema: STEWARD_THRESHOLD_SCHEMA, context: 'releases', threshold: 1, seq: i },
      });
      govEvents.push(ev);
      assert.equal((await client.ingestRelayMessage({ type: 'verdant/thread-event/1', event: ev })).accepted, true);
    }

    const wire: VerdantEnvelopeV2[] = [];
    state.ipnsMailbox = {
      publishEnvelope: async (id: PrismInstanceIdentity, msg: Omit<Parameters<typeof createSignedEnvelopeV2>[1], 'deliveryClass'>) => {
        const envelope = await createSignedEnvelopeV2(id, { ...msg, deliveryClass: 'persistent' });
        wire.push(envelope);
        return { envelope, seq: wire.length };
      },
    };

    const admitted: StitchThread = {
      ...room,
      mlsEpoch: 19,
      participants: [...room.participants, { prismId: newcomer.pid, kind: 'human' as const, label: newcomer.pid }],
    };
    const res = await client.updateThread(admitted);
    assert.equal(res.ok, true);
    assert.equal(wire.length, 1);

    const relayPayload = wire[0]!.payload.relayPayload as StitchRelayPayload;
    const sealed = relayPayload.sealedChat!;
    assert.deepEqual(Object.keys(sealed.recipients).sort(), members.map((m) => m.pid).sort());

    const openedNewcomer = await openChatPayload<StitchRelayPayload>({
      sealed,
      recipientPrismIds: [newcomer.pid],
      hpkePrivateJwk: newcomer.hpke,
    });
    assert.equal(openedNewcomer?.type, 'verdant/thread-updated/1');
    assert.equal(openedNewcomer?.governanceEvents?.length, 24);
    assert.deepEqual(openedNewcomer?.governanceEvents, govEvents);

    for (const existingMember of existing9) {
      const openedExisting = await openChatPayload<StitchRelayPayload>({
        sealed,
        recipientPrismIds: [existingMember.pid],
        hpkePrivateJwk: existingMember.hpke,
      });
      assert.equal(openedExisting?.type, 'verdant/thread-updated/1');
      assert.equal(openedExisting?.thread?.mlsEpoch, 19);
      assert.equal(openedExisting?.governanceEvents, undefined);
    }

    // Verify the serialized bundle fits cleanly under the 8192-byte IPNS identity CID head limit.
    const kp = await createEd25519IpnsKeypair();
    const mb = new VerdantIpnsMailboxClient({
      writeRoutes: ['https://router.invalid'],
      readGateways: [{ url: 'https://router.invalid', kind: 'delegated-routing' }],
      initialState: { schema: 'verdant/ipns-mailbox-state/1', keypair: kp, sequence: 582 },
    });
    const prepBundle = await mb.prepareEnvelopeBundle(owner.identity, {
      destinationKeyId: room.id,
      payloadKind: 'mls-ciphertext',
      payload: { relayPayload },
    });
    assert.ok(te.encode(prepBundle.envJson).byteLength < 8192);
    assert.ok(prepBundle.signedDependencies.length < 35);
  });

  it('a member without a key never holds a message: it goes sealed to held keys now and to the rest later', async () => {
    const client = new VerdantStitchSyncClient();
    const published: Array<{ payloadKind: string; payload: unknown }> = [];
    const kp = async () => {
      const k = (await crypto.subtle.generateKey({ name: 'X25519' }, true, ['deriveBits'])) as CryptoKeyPair;
      return Buffer.from(await crypto.subtle.exportKey('raw', k.publicKey)).toString('base64url');
    };
    const c = client as unknown as {
      bootedRoot: unknown;
      ipnsMailbox: unknown;
      threadsMap: Map<string, unknown>;
      peerProfilesMap: Map<string, unknown>;
      publishToTransports(cfg: unknown, id: unknown, payload: unknown): Promise<{ ok: boolean; error?: string }>;
      retryHeldThreadPayloads(): Promise<void>;
    };
    c.bootedRoot = { keys: { hpke: { x: await kp() } } };
    c.ipnsMailbox = {
      publishEnvelope: async (_id: unknown, env: { payloadKind: string; payload: unknown }) => {
        published.push(env);
      },
    };
    c.threadsMap.set('thr-held', {
      id: 'thr-held',
      participants: [{ prismId: 'prism:me' }, { prismId: 'prism:peer' }],
    });
    const payload = { type: 'verdant/thread-event/1', event: { threadId: 'thr-held', body: 'private words' } };

    // No profile for prism:peer: the message still goes out now, sealed, and never in the clear.
    const res = await c.publishToTransports(null, { prismId: 'prism:me' }, payload);
    assert.equal(res.ok, true);
    assert.equal(published.length, 1);
    assert.equal(published[0]!.payloadKind, 'mls-ciphertext');
    assert.doesNotMatch(JSON.stringify(published[0]!.payload), /private words/);
    const pending = client.getSnapshot().heldDrafts;
    assert.equal(pending.length, 1);
    assert.equal(pending[0]!.sentToOthers, true);
    assert.deepEqual(pending[0]!.waitingFor, ['prism:peer']);

    // Retrying without the key sends nothing more.
    await c.retryHeldThreadPayloads();
    assert.equal(published.length, 1);

    // The key arrives: it goes out again sealed to the whole frozen audience, and the wait ends.
    c.peerProfilesMap.set('prism:peer', { prismId: 'prism:peer', hpkePublicKey: await kp() });
    await c.retryHeldThreadPayloads();
    assert.equal(published.length, 2);
    assert.equal(published[1]!.payloadKind, 'mls-ciphertext');
    assert.doesNotMatch(JSON.stringify(published[1]!.payload), /private words/);
    assert.equal(client.getSnapshot().heldDrafts.length, 0);

    // The audience is frozen: a roster change moves a pending delivery to review, never to new members.
    c.threadsMap.set('thr-held', {
      id: 'thr-held',
      participants: [{ prismId: 'prism:me' }, { prismId: 'prism:peer' }, { prismId: 'prism:retired' }],
    });
    await c.publishToTransports(null, { prismId: 'prism:me' }, { type: 'verdant/thread-event/1', event: { threadId: 'thr-held', body: 'second' } });
    assert.equal(published.length, 3, 'sent at once to everyone with a key');
    assert.deepEqual(client.getSnapshot().heldDrafts[0]!.waitingFor, ['prism:retired']);
    c.threadsMap.set('thr-held', {
      id: 'thr-held',
      participants: [{ prismId: 'prism:me' }, { prismId: 'prism:peer' }, { prismId: 'prism:newcomer' }],
    });
    c.peerProfilesMap.set('prism:newcomer', { prismId: 'prism:newcomer', hpkePublicKey: await kp() });
    await c.retryHeldThreadPayloads();
    assert.equal(published.length, 3, 'not sent to a roster it was not written for');
    const held = client.getSnapshot().heldDrafts[0]!;
    assert.equal(held.needsReview, true);
    assert.equal(client.cancelHeldDraft(held.heldId), true);
    assert.equal(client.getSnapshot().heldDrafts.length, 0);

  });

  it('accepts a thread record only from a member, and an update only from a member of the held record', () => {
    const held = { id: 'thr-x', participants: [{ prismId: 'prism:a' }, { prismId: 'prism:b' }] };
    assert.equal(threadRecordRefusal(undefined, held, 'prism:a'), null);
    assert.equal(threadRecordRefusal(held, { ...held, participants: [...held.participants, { prismId: 'prism:c' }] }, 'prism:b'), null);
    // Planted spoofs: a stranger creates a thread naming others, or adds itself to a held thread.
    assert.match(threadRecordRefusal(undefined, held, 'prism:m') ?? '', /ERR_SPOOFED_THREAD_MEMBERSHIP/);
    assert.match(
      threadRecordRefusal(held, { ...held, participants: [...held.participants, { prismId: 'prism:m' }] }, 'prism:m') ?? '',
      /ERR_SPOOFED_THREAD_MEMBERSHIP/,
    );
  });

  it('a public event from someone else never makes this browser a member of their thread', async () => {
    const alex = await createPrismIdentity({ slug: 'afflom', carrier: 'browser' });
    const ev = await signTestEvent(alex, { threadId: 'thr-private', body: 'early bootstrap words' });
    const client = new VerdantStitchSyncClient();
    const c = client as unknown as {
      identity: unknown;
      ipnsMailbox: unknown;
      threadsMap: Map<string, StitchThread>;
      pollIpnsMailboxesNow(): Promise<number>;
    };
    c.identity = await createPrismIdentity({ slug: 'newuser', carrier: 'browser' });
    c.ipnsMailbox = {
      setReadGateways() {},
      getLocalIpnsName: () => null,
      pollPeerMailbox: async () => ({
        headSeq: 1,
        envelopes: [{ senderPrismId: alex.prismId, payload: { relayPayload: { type: 'verdant/thread-event/1', event: ev } } }],
      }),
    };
    await c.pollIpnsMailboxesNow().catch(() => 0);
    const me = (c.identity as PrismInstanceIdentity).prismId;
    const thread = c.threadsMap.get('thr-private');
    assert.ok(!thread?.participants.some((p) => p.prismId === me), 'the reader is not added as a participant');
  });

  it('a new browser follows no one and lists no one until it is invited or shares a thread', async () => {
    const client = new VerdantStitchSyncClient();
    const polled: string[] = [];
    const c = client as unknown as {
      identity: unknown;
      ipnsMailbox: unknown;
      peersMap: Map<string, unknown>;
      threadsMap: Map<string, StitchThread>;
      peerProfilesMap: Map<string, unknown>;
      pollIpnsMailboxesNow(): Promise<number>;
    };
    const me = await createPrismIdentity({ slug: 'newuser', carrier: 'browser' });
    c.identity = me;
    c.ipnsMailbox = {
      setReadGateways() {},
      getLocalIpnsName: () => null,
      pollPeerMailbox: async (name: string) => {
        polled.push(name);
        return { headSeq: 0, envelopes: [] };
      },
    };
    assert.deepEqual(client.getSnapshot().ipnsPeerMailboxes, []);
    await c.pollIpnsMailboxesNow().catch(() => 0);
    assert.deepEqual(polled, [], 'no mailbox is read by default');
    assert.equal(c.peersMap.size, 0, 'no person is listed by default');

    // Sharing a thread with someone is what makes their mailbox followed.
    c.threadsMap.set('thr-shared', {
      id: 'thr-shared',
      participants: [{ prismId: me.prismId }, { prismId: 'prism:friend' }],
    } as unknown as StitchThread);
    c.peerProfilesMap.set('prism:friend', { prismId: 'prism:friend', ipnsMailbox: 'k51friendmailbox' });
    c.peerProfilesMap.set('prism:stranger', { prismId: 'prism:stranger', ipnsMailbox: 'k51strangermailbox' });
    await c.pollIpnsMailboxesNow().catch(() => 0);
    assert.deepEqual(polled, ['k51friendmailbox']);
  });
});

it('recovers a member message delivered in a poll before the human membership record', async () => {
  const helper = await createPrismIdentity({ slug: 'helper', carrier: 'browser' });
  const owner = await createPrismIdentity({ slug: 'owner', carrier: 'browser' });
  const member = await createPrismIdentity({ slug: 'member', carrier: 'browser' });
  const id = 'thr-receive-order';
  const early = await signTestEvent(helper, { threadId: id, body: 'hello', senderKind: 'agent' });
  const thread: StitchThread = {
    id, title: 'Existing room', schema: 'verdant/universal-thread/1',
    cardinality: 'multi-party', mlsEpoch: 1, createdAt: early.at, updatedAt: early.at,
    participants: [helper, owner, member].map(person => ({
      prismId: person.prismId, kind: person === helper ? 'agent' : 'human', label: person.prismId,
    })),
  };
  const client = new VerdantStitchSyncClient();
  const first = { senderPrismId: helper.prismId, payload: { relayPayload: { type: 'verdant/thread-event/1', event: early } } };
  const second = { senderPrismId: owner.prismId, payload: { relayPayload: { type: 'verdant/thread-updated/1', thread } } };
  let envelopes: Array<typeof first | typeof second> = [first];
  Object.assign(client, { ipnsMailbox: {
    setReadGateways() {}, getLocalIpnsName: () => 'fixture',
    pollPeerMailbox: async () => ({ headSeq: 1, envelopes }),
    retryUnresolvedRelayPayloads: async () => [],
  } });
  await client.pollIpnsMailboxesNow();
  assert.equal(client.getSnapshot().threads.some(t => t.id === id), false);
  envelopes = [second];
  await client.pollIpnsMailboxesNow();
  assert.deepEqual(client.getSnapshot().threads.find(t => t.id === id)?.participants, thread.participants);
  envelopes = [first, second];
  await client.pollIpnsMailboxesNow();
  assert.deepEqual(client.getSnapshot().eventsByThread[id].map(e => e.id), [early.id]);
});

it('restores an archived epoch-32 sender preview and replays its history once', async () => {
  const { saveEncryptedChatArchive } = await import('./verdantEncryptedChat');
  const sender = await createPrismIdentity({ slug: 'archive-helper', carrier: 'browser' });
  const owner = await createPrismIdentity({ slug: 'archive-owner', carrier: 'browser' });
  const id: string = 'thr-saved-room';
  const event = await signTestEvent(sender, { threadId: id, body: 'saved', mlsEpoch: 32, senderKind: 'agent' });
  const preview: StitchThread = {
    schema: 'verdant/universal-thread/1', id, title: id, cardinality: 'multi-party',
    createdAt: event.at, updatedAt: event.at, mlsEpoch: 32,
    participants: [{ prismId: sender.prismId, kind: 'agent', label: 'Helper' }],
  };
  const sample = {
    archive: { threads: [preview], eventsByThread: { [id]: [event] } },
    canonical: { ...preview, title: 'Bootstrap', participants: [...preview.participants,
      { prismId: owner.prismId, kind: 'human' as const, label: 'Owner' }] },
  };
  // An optional local fixture exercises the same assertions with signed production events.
  const fixture: typeof sample = process.env.VERDANT_ARCHIVE_TEST_FIXTURE
    ? JSON.parse((await import('node:fs')).readFileSync(process.env.VERDANT_ARCHIVE_TEST_FIXTURE, 'utf8'))
    : sample;
  const room = fixture.canonical;
  const history = fixture.archive.eventsByThread[room.id];
  const keys = await crypto.subtle.generateKey('X25519', true, ['deriveBits']) as CryptoKeyPair;
  const hpke = await crypto.subtle.exportKey('jwk', keys.privateKey);
  await saveEncryptedChatArchive('stitch-history-v1', fixture.archive, hpke.x!);
  const client = new VerdantStitchSyncClient();
  Object.assign(client, { bootedRoot: { keys: { hpke }, linked: [room.participants.find(p => p.kind === 'human')!.prismId] } });
  await client['restoreEncryptedArchive']();
  assert.equal(client['threadsMap'].has(room.id), false);
  assert.equal(client['rosterPages'].get(room.id)?.size, Math.ceil(history.length / 128));
  for (let attempt = 0; attempt < 2; attempt++) {
    const result = await client.ingestRelayMessage({ type: 'verdant/thread-updated/1', thread: room });
    assert.equal(result.accepted, true, result.reason);
    assert.deepEqual(client.getSnapshot().threads.find(t => t.id === room.id), room);
    assert.deepEqual(client.getSnapshot().eventsByThread[room.id].map(e => e.id), history.map(e => e.id));
  }
});


it('renders signed addressed messages while another peer and a predecessor are blocked, and catches up without duplicates', { timeout: 10000 }, async () => {
  const alice = await createPrismIdentity({ slug: 'alice', carrier: 'browser' });
  const bob = await createPrismIdentity({ slug: 'bob', carrier: 'browser' });
  const hpke = await crypto.subtle.generateKey({ name: 'X25519' }, true, ['deriveBits']) as CryptoKeyPair;
  const receiverKey = await crypto.subtle.exportKey('jwk', hpke.privateKey);
  const aliceMailbox = await createEd25519IpnsKeypair();
  const slowPeer = await createEd25519IpnsKeypair();
  const records = new Map<string, Uint8Array>();
  const route = 'https://test.invalid';
  let unblock!: () => void;
  const held = new Promise<void>((resolve) => { unblock = resolve; });
  const requests = new Set<string>();
  const heldParts = new Set<string>();
  const router: typeof fetch = async (input, init) => {
    const name = new URL(String(input)).pathname.split('/').pop()!;
    if (init?.method === 'PUT') {
      records.set(name, new Uint8Array(init.body as ArrayBuffer));
      return new Response(null, { status: 200 });
    }
    const bytes = records.get(name);
    return bytes ? new Response(bytes.slice()) : new Response(null, { status: 404 });
  };
  const writer = new VerdantIpnsMailboxClient({
    routingUrl: route, fetchImpl: router,
    initialState: { schema: 'verdant/ipns-mailbox-state/1', keypair: aliceMailbox, sequence: 0 },
  });
  const reader = new VerdantIpnsMailboxClient({ routingUrl: route, fetchImpl: async (input, init) => {
    const name = new URL(String(input)).pathname.split('/').pop()!;
    requests.add(name);
    if (name === slowPeer.ipnsName || heldParts.has(name)) await held;
    return router(input, init);
  }});
  const client = new VerdantStitchSyncClient();
  const ctl = client as unknown as {
    identity: PrismInstanceIdentity; bootedRoot: unknown; profilePublished: boolean;
    activeConfig: unknown; ensureMailboxClient(): VerdantIpnsMailboxClient;
  };
  ctl.identity = bob;
  ctl.bootedRoot = { keys: { hpke: receiverKey }, linked: [bob.prismId] };
  ctl.profilePublished = true;
  ctl.activeConfig = { ipnsPeerMailboxes: [slowPeer.ipnsName, aliceMailbox.ipnsName] };
  ctl.ensureMailboxClient = () => reader;
  const thread: StitchThread = {
    schema: 'verdant/universal-thread/1', id: 'thr-live-has-history', title: 'live', cardinality: 'dyadic',
    participants: [{ prismId: alice.prismId, kind: 'human', label: 'Alice' }, { prismId: bob.prismId, kind: 'human', label: 'Bob' }],
    mlsEpoch: 1, createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(),
  };
  await client.ingestRelayMessage({ type: 'verdant/thread-created/1', thread });
  async function publish(body: string) {
    const event = await signTestEvent(alice, { threadId: thread.id, body });
    const sealedChat = await sealChatPayload({ threadId: thread.id, senderPrismId: alice.prismId,
      innerPayload: { type: 'verdant/thread-event/1', event }, recipientHpkeKeys: { [bob.prismId]: receiverKey.x! } });
    const pub = await writer.publishEnvelope(alice, { destinationKeyId: thread.id, payloadKind: 'mls-ciphertext',
      payload: { relayPayload: { type: sealedChat.schema, sealedChat } } });
    if (body === 'live head on cold start') {
      const prev = pub.envelope.payload.prev as { parts: { ipns: string }[] };
      for (const part of prev.parts) heldParts.add(part.ipns);
    }
    return event.id;
  }
  function waitFor(id: string) {
    return new Promise<void>((resolve) => {
      const check = () => {
        if (client.getSnapshot().eventsByThread[thread.id]?.some((ev) => ev.id === id)) {
          unsubscribe();
          resolve();
        }
      };
      const unsubscribe = client.subscribe(check);
      check();
    });
  }
  const archived = await publish('archived');
  const first = await publish('live head on cold start');
  let subsequent: Promise<number> | undefined;
  const rendering = waitFor(first);
  let drained = false;
  const initial = client.pollIpnsMailboxesNow().then(() => { drained = true; });
  try {
    await rendering;
    assert.ok(requests.has(slowPeer.ipnsName));
    assert.equal(drained, false);
    const next = await publish('new head during the same blocked walk');
    const secondRendering = waitFor(next);
    subsequent = client.pollIpnsMailboxesNow();
    await secondRendering;
    assert.equal(drained, false);
  } finally { unblock(); }
  await Promise.all([initial, subsequent]);
  await client.pollIpnsMailboxesNow();
  const rows = client.getSnapshot().eventsByThread[thread.id]!;
  assert.equal(rows.length, 3);
  assert.ok(rows.some((ev) => ev.id === archived));
  assert.equal(new Set(rows.map((ev) => ev.id)).size, 3);
});

it('every active room participant gets a mailbox read when the roster exceeds one cycle', async () => {
  const client = new VerdantStitchSyncClient();
  const names = await Promise.all(Array.from({ length: 10 }, async () => (await createEd25519IpnsKeypair()).ipnsName));
  const polled = new Set<string>();
  const ctl = client as unknown as {
    activeConfig: unknown; threadsMap: Map<string, unknown>;
    ensureMailboxClient(): unknown;
  };
  ctl.activeConfig = { ipnsPeerMailboxes: names };
  ctl.threadsMap.set('large-room', { id: 'large-room', participants: names.map((mb, i) => ({
    prismId: 'prism:peer-' + i, ipnsMailbox: mb, kind: 'human',
  })) });
  ctl.ensureMailboxClient = () => ({
    getLocalIpnsName: () => null,
    pollPeerMailbox: async (mb: string) => {
      polled.add(mb);
      return { headSeq: 0, envelopes: [], refused: [] };
    },
    retryUnresolvedRelayPayloads: async () => [],
  });
  await client.pollIpnsMailboxesNow({ activeThreadId: 'large-room' });
  assert.equal(polled.size, 8);
  await client.pollIpnsMailboxesNow({ activeThreadId: 'large-room' });
  assert.equal(polled.size, names.length);
});

it('preserves every signed ID across two archived rooms larger than 1024 in total, restarts and duplicate addressed rosters', async () => {
  const { saveEncryptedChatArchive, loadEncryptedChatArchive } = await import('./verdantEncryptedChat');
  const { createSignedEnvelopeV2, verifyEnvelopeV2 } = await import('./verdantEnvelopeV2');
  const owner = await createPrismIdentity({ slug: 'history-owner', carrier: 'browser' });
  const member = await createPrismIdentity({ slug: 'history-reader', carrier: 'browser' });
  const foreign = await createPrismIdentity({ slug: 'history-nonmember', carrier: 'browser' });
  const hpkePair = await crypto.subtle.generateKey('X25519', true, ['deriveBits']) as CryptoKeyPair;
  const hpke = await crypto.subtle.exportKey('jwk', hpkePair.privateKey);
  const topics = await Promise.all(['archive-a', 'archive-b'].map(async (id) => {
    const author = await createPrismIdentity({ slug: id, carrier: 'browser' });
    const events = await Promise.all(Array.from({ length: 525 }, (_, i) =>
      signTestEvent(author, { threadId: id, body: id + '-' + i, senderKind: 'agent', mlsEpoch: 32 })));
    const preview: StitchThread = { schema: 'verdant/universal-thread/1', id, title: id, cardinality: 'multi-party',
      mlsEpoch: 32, participants: [{ prismId: author.prismId, kind: 'agent', label: id }],
      createdAt: events[0].at, updatedAt: events[events.length - 1].at };
    const canonical: StitchThread = { ...preview, title: 'Canonical ' + id, mlsEpoch: 34,
      participants: [...preview.participants, { prismId: owner.prismId, kind: 'human', label: 'Owner' },
        { prismId: member.prismId, kind: 'human', label: 'Reader' }] };
    const sealed = await sealChatPayload({ threadId: id, senderPrismId: owner.prismId,
      recipientHpkeKeys: { [member.prismId]: hpke.x! },
      innerPayload: { type: 'verdant/thread-updated/1', thread: canonical } });
    const signed = await createSignedEnvelopeV2(owner, { destinationKeyId: id, deliveryClass: 'persistent',
      payloadKind: 'mls-ciphertext', payload: { relayPayload: { type: sealed.schema, sealedChat: sealed } } });
    const checked = await verifyEnvelopeV2(signed);
    assert.ok(checked.ok);
    return { id, preview, canonical, events, signed };
  }));
  await saveEncryptedChatArchive('stitch-history-v1', { threads: topics.map(t => t.preview),
    eventsByThread: Object.fromEntries(topics.map(t => [t.id, t.events])) }, hpke.x!);
  async function restored() {
    const client = new VerdantStitchSyncClient();
    Object.assign(client, { identity: member, profilePublished: true, bootedRoot: { keys: { hpke }, linked: [member.prismId] } });
    await client['restoreEncryptedArchive']();
    return client;
  }
  const first = await restored();
  assert.equal(first.getSnapshot().threads.length, 0);
  await first['persistEncryptedArchive']();
  const second = await restored();
  assert.equal(second.getSnapshot().threads.length, 0);
  const outsider = await createSignedEnvelopeV2(foreign, { deliveryClass: 'persistent', payloadKind: 'mls-ciphertext',
    destinationKeyId: topics[0].id, payload: topics[0].signed.payload });
  assert.ok((await verifyEnvelopeV2(outsider)).ok);
  const envelopes = [outsider];
  Object.assign(second, { ipnsMailbox: { setReadGateways() {}, getLocalIpnsName: () => 'fixture',
    pollPeerMailbox: async () => ({ headSeq: 2, envelopes }), retryUnresolvedRelayPayloads: async () => [] } });
  await second.pollIpnsMailboxesNow();
  assert.equal(second.getSnapshot().threads.length, 0, 'authentic outsider cannot release a pending room');
  envelopes.splice(0, envelopes.length, ...topics.map(t => t.signed));
  await second.pollIpnsMailboxesNow();
  await second.pollIpnsMailboxesNow();
  function assertHistory(client: VerdantStitchSyncClient) {
    for (const t of topics) {
      assert.deepEqual(client.getSnapshot().threads.find(th => th.id === t.id)?.participants, t.canonical.participants);
      const ids = (client.getSnapshot().eventsByThread[t.id] ?? []).map(e => e.id);
      assert.equal(ids.length, t.events.length, 'all original events in ' + t.id);
      assert.deepEqual([...ids].sort(), t.events.map(e => e.id).sort());
    }
  }
  assertHistory(second);
  const wrong = await signTestEvent(foreign, { threadId: topics[0].id, body: 'not a member' });
  const tampered = { ...topics[1].events[0], body: 'modified in transit' };
  for (const event of [wrong, tampered]) {
    const verdict = await second.ingestRelayMessage({ type: 'verdant/thread-event/1', event });
    assert.equal(verdict.accepted, false);
  }
  await second['persistEncryptedArchive']();
  assertHistory(await restored());

  // A paused tab must not restore its superseded page pointers or replace the committed event sets.
  await first['persistEncryptedArchive']();
  assertHistory(await restored());

  // Exercise a failed migration separately, retaining the encrypted source until the retry can commit.
  await saveEncryptedChatArchive('stitch-history-v1', { threads: topics.map(t => t.preview),
    eventsByThread: Object.fromEntries(topics.map(t => [t.id, t.events])) }, hpke.x!);
  const interrupted = await restored();
  // Interrupt the migration's final write; the previous encrypted archive must still contain all originals.
  const idbDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
  try {
    Object.defineProperty(globalThis, 'indexedDB', { configurable: true, value: {
      open: () => { throw new Error('injected storage failure'); },
    } });
    await interrupted['persistEncryptedArchive']();
    assert.match(interrupted.getSnapshot().lastRefusal ?? '', /could not be saved/);
  } finally {
    if (idbDescriptor) Object.defineProperty(globalThis, 'indexedDB', idbDescriptor);
    else Reflect.deleteProperty(globalThis, 'indexedDB');
  }
  const retained = await loadEncryptedChatArchive<{ eventsByThread: Record<string, StitchThreadEvent[]> }>('stitch-history-v1', hpke);
  for (const t of topics) assert.deepEqual(retained?.eventsByThread[t.id].map(e => e.id), t.events.map(e => e.id));
  await interrupted['persistEncryptedArchive']();
  assert.equal((await restored()).getSnapshot().threads.length, 0);

  const bounded = new VerdantStitchSyncClient();
  const signed = topics.flatMap(t => t.events);
  for (const event of signed.slice(0, 1024)) assert.equal(bounded['holdUntilRoster'](event), true);
  assert.equal(bounded['holdUntilRoster'](signed[1024]), false);
  assert.equal(bounded['pendingRosterEvents'].size, 1024);
  assert.ok(bounded['pendingRosterEvents'].has(signed[0].id));
  assert.ok(bounded.getSnapshot().lastRefusal?.includes(signed[1024].id));
});

it('recovers a signed addressed IPNS event after a crash before archive commit, offline and exactly once', async () => {
  const { listEncryptedArchiveKeys, loadEncryptedChatArchive, saveEncryptedChatArchive } = await import('./verdantEncryptedChat');
  const { sha256HexBytes } = await import('./verdantPushClient');
  const author = await createPrismIdentity({slug: 'journal-author', carrier: 'browser'});
  const reader = await createPrismIdentity({slug: 'journal-reader', carrier: 'browser'});
  const kp = await crypto.subtle.generateKey('X25519', true, ['deriveBits']) as CryptoKeyPair;
  const hpke = await crypto.subtle.exportKey('jwk', kp.privateKey);
  const at = new Date().toISOString();
  const room: StitchThread = {schema:'verdant/universal-thread/1',id:'thr-commit-before-seen',title:'original room',cardinality:'dyadic',
    mlsEpoch:1,createdAt:at,updatedAt:at,participants:[author,reader].map(i=>({prismId:i.prismId,kind:'human',label:i.prismId}))};
  const previous = await signTestEvent(author,{threadId:room.id,body:'original'});
  const event = await signTestEvent(author,{threadId:room.id,kind:'proposal',mlsEpoch:2,body:'proposal'});
  const newClient = () => {
    const c = new VerdantStitchSyncClient();
    Object.assign(c,{identity:reader, bootedRoot:{keys:{hpke},linked:[reader.prismId]}});
    return c;
  };
  const prefix=`stitch-ipns-incoming-v1/${reader.prismId}/${hpke.x}/`;
  await saveEncryptedChatArchive('stitch-history-v1',{threads:[room],eventsByThread:{[room.id]:[previous]}},hpke.x!);
  const wire={type:'verdant/encrypted-chat/1',sealedChat:await sealChatPayload({threadId:room.id,senderPrismId:author.prismId,
    recipientHpkeKeys:{[reader.prismId]:hpke.x!},innerPayload:{type:'verdant/thread-event/1',event}})};
  const bytes=te.encode(JSON.stringify(wire));
  const envelope=await createSignedEnvelopeV2(author,{destinationKeyId:room.id,deliveryClass:'persistent',payloadKind:'mls-ciphertext',
    payload:{relayPayloadRef:{sha256:await sha256HexBytes(bytes),bytes:bytes.length,parts:[]}}});
  const unavailable={resolveRelayPayload:async()=>undefined} as unknown as VerdantIpnsMailboxClient;
  const online={resolveRelayPayload:async()=>wire} as unknown as VerdantIpnsMailboxClient;
  const initial=newClient();
  await initial['restoreEncryptedArchive']();
  await initial['retainIpnsPacket'](envelope);
  await initial['displayVerifiedIpnsMessage'](online,envelope);
  assert.deepEqual(initial.getSnapshot().eventsByThread[room.id].map(e=>e.id),[previous.id], 'future epoch waits');
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[prefix+envelope.digest]);

  const restarted=newClient();
  await restarted['restoreEncryptedArchive']();
  await restarted.ingestRelayMessage({type:'verdant/thread-updated/1',thread:{...room,mlsEpoch:2}});
  await restarted['persistEncryptedArchive'](true);
  Object.assign(restarted,{persistEncryptedArchive:async()=>{throw new Error('simulated transaction abort');}});
  await restarted['replayIpnsPackets'](unavailable);
  assert.ok(restarted.getSnapshot().eventsByThread[room.id].some(e=>e.id===event.id),'in-memory render');
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[prefix+envelope.digest],'render cannot retire intent on failed archive');
  const before=await loadEncryptedChatArchive<{eventsByThread:Record<string,StitchThreadEvent[]>}>('stitch-history-v1',hpke,true);
  assert.ok(!before!.eventsByThread[room.id].some(e=>e.id===event.id),'failed write left disk intact');

  const recovered=newClient();
  await recovered['restoreEncryptedArchive']();
  await recovered['replayIpnsPackets'](unavailable);
  await recovered['replayIpnsPackets'](unavailable);
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[],'retire only with encrypted archive');
  const after=await loadEncryptedChatArchive<{eventsByThread:Record<string,StitchThreadEvent[]>}>('stitch-history-v1',hpke,true);
  assert.deepEqual(after!.eventsByThread[room.id].map(e=>e.id).sort(),[previous.id,event.id].sort());

  // An old tab may arrive after the winning transaction, with either the descriptor or its resolved wire.
  await initial['retainIpnsPacket'](envelope);
  await saveEncryptedChatArchive(prefix+envelope.digest,{envelope,wire},hpke.x!,{guardAdmissionWith:hpke});
  const noReads={resolveRelayPayload:async()=>{throw new Error('already admitted wrapper requested detached parts');}} as unknown as VerdantIpnsMailboxClient;
  const next=newClient();
  await next['restoreEncryptedArchive']();
  await next['displayVerifiedIpnsMessage'](noReads,envelope);
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[],'both stale writes are suppressed');
  assert.deepEqual(next.getSnapshot().eventsByThread[room.id].map(e=>e.id).sort(),[previous.id,event.id].sort());

  const later=await signTestEvent(author,{threadId:room.id,mlsEpoch:2,body:'another signed event'});
  const laterWire={type:'verdant/encrypted-chat/1',sealedChat:await sealChatPayload({threadId:room.id,senderPrismId:author.prismId,
    recipientHpkeKeys:{[reader.prismId]:hpke.x!},innerPayload:{type:'verdant/thread-event/1',event:later}})};
  const laterBytes=te.encode(JSON.stringify(laterWire));
  const other=await createSignedEnvelopeV2(author,{destinationKeyId:room.id,deliveryClass:'persistent',payloadKind:'mls-ciphertext',
    payload:{relayPayloadRef:{sha256:await sha256HexBytes(laterBytes),bytes:laterBytes.length,parts:[]}}});
  await next['retainIpnsPacket'](other);
  await next['displayVerifiedIpnsMessage'](unavailable,other);
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[prefix+other.digest]);
  await next['replayIpnsPackets']({resolveRelayPayload:async()=>laterWire} as unknown as VerdantIpnsMailboxClient);
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),[]);
  assert.deepEqual(next.getSnapshot().eventsByThread[room.id].map(e=>e.id).sort(),[previous.id,event.id,later.id].sort());
});

it('drains every local ciphertext page while four unrelated detached reads are stalled', {timeout:10000}, async () => {
  const {saveEncryptedChatArchive, loadEncryptedChatArchive, listEncryptedArchiveKeys} = await import('./verdantEncryptedChat');
  const {sha256HexBytes} = await import('./verdantPushClient');
  const owner = await createPrismIdentity({slug:'scan-owner',carrier:'browser'});
  const reader = await createPrismIdentity({slug:'scan-reader',carrier:'browser'});
  const kp = await crypto.subtle.generateKey('X25519',true,['deriveBits']) as CryptoKeyPair;
  const hpke = await crypto.subtle.exportKey('jwk',kp.privateKey);
  const at = new Date().toISOString();
  const room: StitchThread = {schema:'verdant/universal-thread/1', id:'thr-pending-scan',title:'Scan',cardinality:'dyadic',
    mlsEpoch:1,createdAt:at,updatedAt:at,participants:[owner,reader].map(i=>({prismId:i.prismId,kind:'human',label:i.prismId}))};
  const client = new VerdantStitchSyncClient();
  Object.assign(client,{identity:reader,bootedRoot:{keys:{hpke},linked:[reader.prismId]}});
  await saveEncryptedChatArchive('stitch-history-v1',{threads:[room],eventsByThread:{[room.id]:[]}},hpke.x!);
  await client['restoreEncryptedArchive']();
  const prefix = client['ipnsPacketPrefix']();
  async function makePacket(i:number) {
    const event=await signTestEvent(owner,{threadId:room.id,body:'test '+i});
    const wire={type:'verdant/encrypted-chat/1',sealedChat:await sealChatPayload({threadId:room.id,senderPrismId:owner.prismId,
      recipientHpkeKeys:{[reader.prismId]:hpke.x!},innerPayload:{type:'verdant/thread-event/1',event}})};
    const bytes=te.encode(JSON.stringify(wire));
    const envelope=await createSignedEnvelopeV2(owner,{destinationKeyId:room.id,deliveryClass:'persistent',payloadKind:'mls-ciphertext',
      payload:{relayPayloadRef:{sha256:await sha256HexBytes(bytes),bytes:bytes.length,parts:[]}}});
    return {event,wire,envelope};
  }
  const packets = await Promise.all(Array.from({length:24},(_,i)=>makePacket(i)));
  packets.sort((a,b)=>a.envelope.digest<b.envelope.digest?-1:1);
  for (const [index,packet] of packets.entries()) {
    await saveEncryptedChatArchive(prefix+packet.envelope.digest,index<4?{envelope:packet.envelope}:packet,hpke.x!);
  }
  let start!:()=>void, release!:()=>void, active=0;
  const started=new Promise<void>(yes=>{start=yes}), paused=new Promise<void>(yes=>{release=yes});
  const mailbox={resolveRelayPayload:async()=>{if(++active===4)start();await paused;return undefined;}} as unknown as VerdantIpnsMailboxClient;
  const first=client['replayIpnsPackets'](mailbox);
  let second:Promise<void>|undefined;
  try {
    await started;
    const archived=async()=>(await loadEncryptedChatArchive<{eventsByThread:Record<string,StitchThreadEvent[]>}>('stitch-history-v1',hpke,true))!.eventsByThread[room.id].map(e=>e.id).sort();
    const wanted=packets.slice(4).map(p=>p.event.id).sort();
    assert.deepEqual(await archived(),wanted,'all local pages committed before unrelated network reads finish');
    const later=await makePacket(24);
    await saveEncryptedChatArchive(prefix+later.envelope.digest,later,hpke.x!);
    second=client['replayIpnsPackets'](mailbox);
    await client['ipnsReplay'];
    assert.deepEqual(await archived(),[...wanted,later.event.id].sort(),'new local work remains independent of the previous stalled pool');
    assert.equal(active,4,'overlapping local scans never create extra detached fetches');
  } finally {
    release();
    await Promise.all([first,second]);
  }
  assert.deepEqual(await listEncryptedArchiveKeys(prefix),packets.slice(0,4).map(p=>prefix+p.envelope.digest));
});

it('adopts a running stock chat and mailbox in place across module generations', async () => {
  const live = new VerdantStitchSyncClient();
  const stockMethods = Object.create(VerdantStitchSyncClient.prototype, {
    pairedChatState: {value: undefined}, resumeAdoptedClient: {value: undefined},
  });
  Object.setPrototypeOf(live, stockMethods);
  const mailbox = new VerdantIpnsMailboxClient();
  const oldMailbox = Object.create(VerdantIpnsMailboxClient.prototype, {
    pollPeerMailbox: {value: async () => { throw new Error('stale mailbox reader'); }},
  });
  Object.setPrototypeOf(mailbox, oldMailbox);
  const reader = await createPrismIdentity({slug:'hot-readback',carrier:'browser'});
  const stream = Object.assign(new EventTarget(), {close: () => assert.fail('active stream closed')});
  const receipt = Promise.resolve();
  Object.assign(live, {started:true, identity:reader, ipnsMailbox:mailbox, es:stream,
    activeThreadId:'thr-retained', ingestQueue:receipt});
  const snapshot = live.getSnapshot();
  const subscribe = live.subscribe;
  let notices = 0;
  const unsubscribe = subscribe(() => { notices++; });
  const adopted = VerdantStitchSyncClient.adoptHotClient(live);
  assert.equal(adopted, live);
  assert.equal(adopted.getSnapshot(), snapshot);
  assert.equal(adopted.subscribe, subscribe);
  assert.equal(adopted['identity'], reader);
  assert.equal(adopted['es'] as unknown, stream);
  assert.equal(adopted['ingestQueue'], receipt);
  assert.equal(adopted['activeThreadId'], 'thr-retained');
  assert.equal(adopted['ipnsMailbox'],mailbox);
  assert.equal(mailbox.pollPeerMailbox,VerdantIpnsMailboxClient.prototype.pollPeerMailbox);
  assert.equal(adopted.pairedChatState('thr-retained'),null);
  assert.equal(typeof adopted['pushSubscriptions'].current, 'function');
  assert.equal(adopted['receiptTransport'],adopted['directPeerDeliverer']);
  const transport = adopted['directPeerDeliverer'];
  const readState = adopted['ipnsHistoryReads'];
  assert.equal(VerdantStitchSyncClient.adoptHotClient(live), live);
  assert.equal(adopted['directPeerDeliverer'],transport);
  assert.equal(adopted['ipnsHistoryReads'],readState);
  adopted['emit']();
  assert.equal(notices,1);
  unsubscribe();
  adopted['emit']();
  assert.equal(notices,1);
});

it('rejects an incompatible hot client before changing its prototype or active reader', () => {
  const live = Object.create(null);
  const mailbox = Object.create(null);
  Object.assign(live,{ipnsMailbox:mailbox, subscribe() {}, getSnapshot() {return {};}});
  assert.throws(() => VerdantStitchSyncClient.adoptHotClient(live), /cannot adopt/);
  assert.equal(Object.getPrototypeOf(live),null);
  assert.equal(Object.getPrototypeOf(mailbox),null);
});
