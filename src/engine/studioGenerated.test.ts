import assert from 'node:assert/strict';
import { createFixtureAssessor } from './releaseQualification.fixture.mjs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { VerdantMcpRuntime } from '../../scripts/verdant-mcp-server';
import {
  createPrismIdentity,
  shardStch2KofN,
} from './stitchKernelCustody';
import { createSignedEnvelopeV2, verifyEnvelopeV2 } from './verdantEnvelopeV2';
import { VerdantIpnsMailboxClient } from './verdantIpnsMailbox';
import { createEd25519IpnsKeypair } from './verdantOpenTransport';
import {
  bootBrowserRootIdentity,
  isThreadVisibleForLinkedIds,
  LEGACY,
  Refusal,
  ROOT,
  updateRootMailboxProgress,
  type LegacyStorageLike,
  type RootCustodyStore,
  type RootIdentityRecord,
} from './verdantRootIdentity';
import {
  createSealedPushOffer,
  peerPushScope,
  PushEngine,
  PushFlow,
} from './verdantPushClient';
import * as HistoryKappa from '../generated/studio/history-kappa.mjs';
import { verifyEnvelope as studioVerifyEnvelope } from '../generated/studio/history-envelope.mjs';
import {
  ENCRYPTED_CHAT_SCHEMA,
  hasArchivedIpnsPacket,
  lastEncryptedArchiveKey,
  listEncryptedArchiveKeys,
  loadEncryptedChatArchive,
  openChatPayload,
  saveEncryptedChatArchive,
  sealChatPayload,
} from './verdantEncryptedChat';

function makeMemoryCustody(): RootCustodyStore & { readonly map: Map<string, RootIdentityRecord> } {
  const map = new Map<string, RootIdentityRecord>();
  return {
    map,
    async get(k) {
      const v = map.get(k);
      return v ? (JSON.parse(JSON.stringify(v)) as RootIdentityRecord) : null;
    },
    async put(k, v) {
      map.set(k, JSON.parse(JSON.stringify(v)) as RootIdentityRecord);
    },
    async delete(k) {
      map.delete(k);
    },
  };
}

function makeMemoryLegacy(initial: Record<string, string> = {}): LegacyStorageLike & {
  readonly map: Map<string, string>;
} {
  const map = new Map<string, string>(Object.entries(initial));
  return {
    map,
    getItem: (k) => map.get(k) ?? null,
    setItem: (k, v) => {
      map.set(k, v);
    },
    removeItem: (k) => {
      map.delete(k);
    },
  };
}

describe('Studio-Generated Identity, History, Secure Push & MCP Cutover Suite (347b245c)', () => {
  it('migrates split Chromebook localStorage records (afflom + device-*) back to canonical root, preserves IPNS seq 25, links both IDs, and fails closed on corruption', async () => {
    const custody = makeMemoryCustody();
    const afflomId = await createPrismIdentity({ slug: 'afflom', carrier: 'browser' });
    const deviceId = await createPrismIdentity({ slug: 'device', carrier: 'browser' });
    const mailboxKp = await createEd25519IpnsKeypair();

    // Sign a real verdant/envelope/2 as afflomId to serve as the held mailbox head chainSigner
    const lastEnv = await createSignedEnvelopeV2(afflomId, {
      deliveryClass: 'persistent',
      payloadKind: 'thread-event',
      destinationKeyId: 'thr-ef2ca26ed759',
      payload: { ipnsMailbox: mailboxKp.ipnsName, note: 'seq25' },
    });

    const legacy = makeMemoryLegacy({
      'verdant-ui:device-identity:v1': JSON.stringify(deviceId),
      verdant_browser_prism_identity_v1: JSON.stringify(afflomId),
      verdant_public_ipns_mailbox_v1: JSON.stringify({
        schema: 'verdant/ipns-mailbox-state/1',
        keypair: mailboxKp,
        sequence: 25,
        lastEnvelopeJson: JSON.stringify(lastEnv),
        lastEnvelopeId: lastEnv.id,
        lastEnvelopeDigest: lastEnv.digest,
      }),
    });

    const migrated = await bootBrowserRootIdentity({ custody, legacy });
    assert.equal(migrated.boot, 'migrated');
    assert.equal(migrated.prismId, afflomId.prismId);
    assert.deepEqual(migrated.linked, [afflomId.prismId, deviceId.prismId]);
    assert.equal(migrated.mailboxKeypair.ipnsName, mailboxKp.ipnsName);
    assert.equal(migrated.mailboxSequence, 25);
    assert.equal(migrated.mailboxLastEnvelopeId, lastEnv.id);

    // All legacy localStorage identity/mailbox keys must be purged so split-key storage cannot recur
    assert.equal(legacy.getItem('verdant-ui:device-identity:v1'), null);
    assert.equal(legacy.getItem('verdant_browser_prism_identity_v1'), null);
    assert.equal(legacy.getItem('verdant_public_ipns_mailbox_v1'), null);

    // Studio threadVisible shows threads for BOTH primary and linked IDs, and refuses non-member threads
    assert.equal(
      isThreadVisibleForLinkedIds(
        { id: 'thr-ef2ca26ed759', participants: [{ prismId: afflomId.prismId }] },
        migrated.linked,
      ),
      true,
    );
    assert.equal(
      isThreadVisibleForLinkedIds(
        { id: 'thr-device-only', participants: [{ prismId: deviceId.prismId }] },
        migrated.linked,
      ),
      true,
    );
    assert.equal(
      isThreadVisibleForLinkedIds(
        { id: 'thr-stranger', participants: [{ prismId: 'prism:stranger-deadbeef' }] },
        migrated.linked,
      ),
      false,
    );

    // Reload keeps the exact same root ID, mailbox, and monotonic sequence
    const reloaded = await bootBrowserRootIdentity({ custody, legacy });
    assert.equal(reloaded.boot, 'loaded');
    assert.equal(reloaded.prismId, afflomId.prismId);
    assert.equal(reloaded.mailboxSequence, 25);

    // Sequence regression MUST be refused
    await assert.rejects(
      () =>
        updateRootMailboxProgress(
          { keypair: mailboxKp, sequence: 24 },
          custody,
        ),
      (err: unknown) => err instanceof Refusal && (err as { code?: string }).code === 'ERR_SEQUENCE_REGRESSION',
    );
    await updateRootMailboxProgress({ keypair: mailboxKp, sequence: 26 }, custody);
    const afterAdvance = await bootBrowserRootIdentity({ custody, legacy });
    assert.equal(afterAdvance.mailboxSequence, 26);

    // Split key storage lingering in localStorage MUST be refused with ERR_SPLIT_KEY_STORAGE
    legacy.setItem!(LEGACY.mailbox, JSON.stringify({ keypair: mailboxKp, sequence: 26 }));
    await assert.rejects(
      () => bootBrowserRootIdentity({ custody, legacy }),
      (err: unknown) => err instanceof Refusal && (err as { code?: string }).code === 'ERR_SPLIT_KEY_STORAGE',
    );
    legacy.removeItem(LEGACY.mailbox);

    // Corrupt root private key MUST refuse with ERR_ROOT_IDENTITY_UNAVAILABLE (never mint prism:device-*)
    const badRoot = await custody.get(ROOT);
    await custody.put(ROOT, {
      ...badRoot!,
      privateKeyJwk: { ...badRoot!.privateKeyJwk, d: 'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA' },
    });
    await assert.rejects(
      () => bootBrowserRootIdentity({ custody, legacy }),
      (err: unknown) =>
        err instanceof Refusal && (err as { code?: string }).code === 'ERR_ROOT_IDENTITY_UNAVAILABLE',
    );

    // Missing root while threads are held MUST refuse with ERR_ROOT_IDENTITY_UNAVAILABLE
    const emptyCustody = makeMemoryCustody();
    await assert.rejects(
      () =>
        bootBrowserRootIdentity({
          custody: emptyCustody,
          legacy: makeMemoryLegacy(),
          threadsHeld: true,
        }),
      (err: unknown) =>
        err instanceof Refusal && (err as { code?: string }).code === 'ERR_ROOT_IDENTITY_UNAVAILABLE',
    );
  });

  it('walks unbounded IPNS prev chains beyond the old 16-message cap (22/22 envelopes chronologically) and refuses locale-ambiguous key order', async () => {
    const records = new Map<string, Uint8Array>();
    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === 'string' ? input : input.toString();
      const name = decodeURIComponent((url.split('/routing/v1/ipns/')[1] ?? '').split('?')[0]);
      if (init?.method === 'PUT') {
        const body = init.body as Uint8Array;
        records.set(name, new Uint8Array(body));
        return new Response(null, { status: 200 });
      }
      const held = records.get(name);
      if (!held) return new Response(null, { status: 404 });
      return new Response(Buffer.from(held), {
        status: 200,
        headers: { 'Content-Type': 'application/vnd.ipfs.ipns-record' },
      });
    };

    const senderId = await createPrismIdentity({ slug: 'afflom', carrier: 'browser' });
    const senderKp = await createEd25519IpnsKeypair();
    const publisher = new VerdantIpnsMailboxClient({
      routingUrl: 'https://mock-ipns.test',
      fetchImpl: mockFetch,
      initialState: {
        schema: 'verdant/ipns-mailbox-state/1',
        keypair: senderKp,
        sequence: 0,
      },
    });

    for (let i = 1; i <= 22; i += 1) {
      await publisher.publishEnvelope(senderId, {
        destinationKeyId: 'thr-ef2ca26ed759',
        payload: { seqIndex: i, text: `message-${i}` },
      });
    }

    const reader = new VerdantIpnsMailboxClient({
      routingUrl: 'https://mock-ipns.test',
      fetchImpl: mockFetch,
    });
    const polled = await reader.pollPeerMailbox(senderKp.ipnsName);
    assert.equal(polled.envelopes.length, 22);
    assert.equal(polled.recoveredFromPrev, 21);
    assert.equal(polled.refused.length, 0);
    assert.deepEqual(
      polled.envelopes.map((e) => (e.payload as { seqIndex: number }).seqIndex),
      Array.from({ length: 22 }, (_, idx) => idx + 1),
    );

    // Studio verifyEnvelope agrees on BLAKE3 digest and signature
    const vStudio = await studioVerifyEnvelope(new TextEncoder().encode(JSON.stringify(polled.envelopes[0])));
    assert.equal(vStudio.signatureOk, true);
    assert.equal(vStudio.digest, polled.envelopes[0].digest);

    // Locale-ambiguous sibling keys ("B" vs "a") refused with ERR_KEY_ORDER
    const ambiguousEnv = await createSignedEnvelopeV2(senderId, {
      deliveryClass: 'persistent',
      payloadKind: 'thread-event',
      destinationKeyId: 'thr-ef2ca26ed759',
      payload: { B: 1, a: 2 },
    });
    const refused = await verifyEnvelopeV2(ambiguousEnv);
    assert.equal(refused.ok, false);
    if (!refused.ok) assert.equal(refused.code, 'ERR_KEY_ORDER');
  });

  it('runs Studio HPKE sealed offer, RFC 8291 aes128gcm push roundtrip, VAPID check, and push-flow window/rotation', async () => {
    assert.equal(peerPushScope('Claude-C401E749'), './push/claude-c401e749/');

    // HPKE sealed offer roundtrip
    const peerHpke = await PushEngine.x25519Generate();
    const offer = await createSealedPushOffer({
      peerHpkePublicB64u: PushEngine.b64u(peerHpke.pk),
      subscription: {
        endpoint: 'https://updates.push.services.mozilla.com/wpush/v2/test-secret',
        keys: { p256dh: 'BTestP256dhKey', auth: 'TestAuthSecret' },
      },
      signedBy: 'prism:agent-adaa9c23',
    });
    const opened = JSON.parse(
      new TextDecoder().decode(
        await PushEngine.openOffer(peerHpke.sk, PushEngine.unb64u(offer.enc), PushEngine.unb64u(offer.ct)),
      ),
    ) as { endpoint: string; signedBy: string };
    assert.equal(opened.endpoint, 'https://updates.push.services.mozilla.com/wpush/v2/test-secret');
    assert.equal(opened.signedBy, 'prism:agent-adaa9c23');

    // RFC 8291 aes128gcm encryptPush -> decryptPush roundtrip
    const uaPair = await crypto.subtle.generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits']);
    const uaSk = await PushEngine.p256Private(await crypto.subtle.exportKey('jwk', uaPair.privateKey));
    const uaPk = new Uint8Array(await crypto.subtle.exportKey('raw', uaPair.publicKey));
    const auth = crypto.getRandomValues(new Uint8Array(16));
    const plaintext = new TextEncoder().encode('verdant-encrypted-push-block');
    const body = await PushEngine.encryptPush(uaPk, auth, plaintext);
    const decrypted = await PushEngine.decryptPush({ sk: uaSk, pk: uaPk }, auth, body);
    assert.deepEqual(decrypted, plaintext);

    // Studio push-flow: respects budget rotation before 410 and resumes cleanly
    const blocks = await Promise.all(
      [1, 2, 3, 4, 5].map(async (n) => {
        const bytes = new TextEncoder().encode(`block-${n}`);
        return { cid: await PushEngine.cidOf(bytes), bytes };
      }),
    );
    const pendingAcks: string[] = [];
    let sendIdx = 0;
    const result = await PushFlow.sendBlocks({
      blocks,
      window: 2,
      budget: 2,
      send: async (bytes: Uint8Array) => {
        const cid = await PushEngine.cidOf(bytes);
        pendingAcks.push(cid);
        sendIdx += 1;
        return { status: 201 };
      },
      reregister: async () => async (bytes: Uint8Array) => {
        const cid = await PushEngine.cidOf(bytes);
        pendingAcks.push(cid);
        return { status: 201 };
      },
      nextReceipt: async () => pendingAcks.shift() ?? null,
    });
    assert.equal(result.acked, 5);
    assert.equal(result.rotations, 2);
    assert.ok(sendIdx >= 2);
  });

  it('wires all 9 Studio MCP push, ancestry, cutover tools and compact verdant://capsule/<kappa> into VerdantMcpRuntime', async () => {
    const tmp = mkdtempSync(join(tmpdir(), 'verdant-studio-mcp-'));
    const postedPushes: Array<{ url: string; headers: Record<string, string>; bodyLen: number }> = [];
    const mockFetch: typeof fetch = async (input, init) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.startsWith('https://updates.push.services.mozilla.com/')) {
        const body = init?.body as Uint8Array;
        postedPushes.push({
          url,
          headers: (init?.headers ?? {}) as Record<string, string>,
          bodyLen: body?.byteLength ?? 0,
        });
        return new Response(null, { status: 201 });
      }
      return new Response(null, { status: 404 });
    };

    const runtime = new VerdantMcpRuntime({
      cwd: tmp,
      dataDir: join(tmp, 'mcp'),
      custodyDir: join(tmp, 'custody'),
      fetchImpl: mockFetch,
      followedMailboxes: [],
    });

    try {
      // 1. tools/list exposes all 9 new Studio tools
      const listed = await runtime.handleJsonRpc({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} });
      const names = new Set(
        ((listed?.result as { tools?: Array<{ name: string }> })?.tools ?? []).map((t) => t.name),
      );
      for (const required of [
        'verdant_push_profile',
        'verdant_push_register',
        'verdant_push_send',
        'verdant_push_inbox',
        'verdant_forge_has_commits',
        'verdant_custody_put_authority',
        'verdant_forge_run_queue',
        'verdant_forge_receipt',
        'verdant_thread_event',
      ]) {
        assert.ok(names.has(required), `missing tool ${required}`);
      }

      // 2. verdant_push_profile returns derived HPKE + VAPID public keys without leaking secrets
      const profRes = await runtime.callTool('verdant_push_profile', {});
      assert.equal(profRes.isError, false);
      const profile = JSON.parse(profRes.content[0].text) as {
        schema: string;
        prismId: string;
        hpkePublicKey: string;
        vapidPublicKey: string;
        endpoint?: string;
      };
      assert.equal(profile.schema, 'verdant/substrate-profile/1');
      assert.ok(profile.hpkePublicKey.length > 20);
      assert.ok(profile.vapidPublicKey.length > 40);
      assert.equal(profile.endpoint, undefined);

      // 3. verdant_push_register binds HPKE-sealed Codex subscription, then verdant_push_send delivers RFC 8291 push
      const uaPair = await crypto.subtle.generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits']);
      const uaPk = new Uint8Array(await crypto.subtle.exportKey('raw', uaPair.publicKey));
      const auth = crypto.getRandomValues(new Uint8Array(16));
      const sealed = await createSealedPushOffer({
        peerHpkePublicB64u: profile.hpkePublicKey,
        subscription: {
          endpoint: 'https://updates.push.services.mozilla.com/wpush/v2/codex-channel',
          keys: { p256dh: PushEngine.b64u(uaPk), auth: PushEngine.b64u(auth) },
        },
        signedBy: 'prism:agent-adaa9c23',
      });
      const regRes = await runtime.callTool('verdant_push_register', {
        peer: 'prism:agent-adaa9c23',
        enc: sealed.enc,
        ct: sealed.ct,
      });
      assert.equal(regRes.isError, false);
      assert.equal(JSON.parse(regRes.content[0].text).registered, 'prism:agent-adaa9c23');

      const sendRes = await runtime.callTool('verdant_push_send', {
        peer: 'prism:agent-adaa9c23',
        blockBase64url: PushEngine.b64u(new TextEncoder().encode('hello-codex-over-443-push')),
      });
      assert.equal(sendRes.isError, false);
      const sentInfo = JSON.parse(sendRes.content[0].text) as { cid: string; transport: string; status: number };
      assert.equal(sentInfo.transport, 'accepted');
      assert.equal(sentInfo.status, 201);
      assert.equal(postedPushes.length, 1);
      assert.equal(postedPushes[0].headers['Content-Encoding'], 'aes128gcm');
      assert.match(postedPushes[0].headers.Authorization, /^vapid t=/);

      // 4. Push inbox idempotency + verdant_custody_put_authority from 2-level wrapped manifest
      const adapter = runtime.getStudioAdapter();
      const rawAuthority = new TextEncoder().encode('studio-verified-authority-payload-0123456789');
      const authSha = createHash('sha256').update(rawAuthority).digest('hex');
      const c1 = await adapter.acceptInboxBlock(rawAuthority.subarray(0, 20));
      const c2 = await adapter.acceptInboxBlock(rawAuthority.subarray(20));
      const c1Dup = await adapter.acceptInboxBlock(rawAuthority.subarray(0, 20));
      assert.equal(c1Dup.acceptedAt, c1.acceptedAt); // idempotent duplicate acceptance

      const rawAuthorityCid = await PushEngine.cidOf(rawAuthority);
      const innerManifest = new TextEncoder().encode(
        JSON.stringify({
          schema: 'verdant/file-manifest/1',
          size: rawAuthority.byteLength,
          sha256: authSha,
          fileCid: rawAuthorityCid,
          chunks: [c1.cid, c2.cid],
        }),
      );
      const innerChunk = await adapter.acceptInboxBlock(innerManifest);
      const outerManifest = new TextEncoder().encode(
        JSON.stringify({
          schema: 'verdant/file-manifest/1',
          wrapsManifest: true,
          size: innerManifest.byteLength,
          sha256: createHash('sha256').update(innerManifest).digest('hex'),
          fileCid: innerChunk.cid,
          chunks: [innerChunk.cid],
        }),
      );
      const outerBlock = await adapter.acceptInboxBlock(outerManifest);

      const inboxRes = await runtime.callTool('verdant_push_inbox', {});
      assert.equal(inboxRes.isError, false);
      assert.equal(JSON.parse(inboxRes.content[0].text).accepted.length, 4);

      const putAuthRes = await runtime.callTool('verdant_custody_put_authority', {
        sha256: authSha,
        pushInboxCid: outerBlock.cid,
        label: 'test-authority',
      });
      assert.equal(putAuthRes.isError, false);
      const putAuth = JSON.parse(putAuthRes.content[0].text) as { ok: boolean; bytes: number; alreadyHeld: boolean };
      assert.equal(putAuth.ok, true);
      assert.equal(putAuth.bytes, rawAuthority.byteLength);
      assert.equal(putAuth.alreadyHeld, false);

      // 5. Compact verdant://capsule/<kappa> omits shards array by default + verdant_forge_has_commits + run_queue + receipt
      const capPayload = new TextEncoder().encode('synthetic-capsule-payload-for-cutover-test');
      const kappa = createHash('sha256').update(capPayload).digest('hex');
      const shards = await shardStch2KofN(capPayload, 4, 8);
      const headCommit = '347b245c18826267dc3536719fbd11fe3327f89f';
      const oldCommit = '7c9d56d900000000000000000000000000000001';
      const missingCommit = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
      const capDir = join(tmp, 'custody', kappa);
      mkdirSync(capDir, { recursive: true });
      for (const s of shards) {
        writeFileSync(join(capDir, `shard-${s.index}.stch`), s.rawBytes);
      }
      writeFileSync(
        join(capDir, 'pin.json'),
        JSON.stringify({
          spec: 'verdant/git-history-pin/2',
          name: 'stitch://verdant/studio',
          capsuleKappa: kappa,
          capsuleByteLen: capPayload.byteLength,
          dataShardsK: 4,
          totalShardsN: 8,
          head: 'refs/heads/main',
          refs: { 'refs/heads/main': headCommit },
          commits: [oldCommit, headCommit],
          shards: shards.map((s) => ({
            index: s.index,
            sha256: s.payloadRootHex,
            bytes: s.rawBytes.byteLength,
          })),
        }),
      );

      const capRead = await runtime.handleJsonRpc({
        jsonrpc: '2.0',
        id: 2,
        method: 'resources/read',
        params: { uri: `verdant://capsule/${kappa}` },
      });
      const capText = ((capRead?.result as { contents?: Array<{ text: string }> })?.contents?.[0]?.text) ?? '';
      assert.ok(capText.length < 2048);
      const capSummary = JSON.parse(capText) as { headCommit: string; shards?: unknown };
      assert.equal(capSummary.headCommit, headCommit);
      assert.equal(capSummary.shards, undefined);

      const hasRes = await runtime.callTool('verdant_forge_has_commits', {
        capsuleKappa: kappa,
        commits: [oldCommit, headCommit, missingCommit],
      });
      assert.equal(hasRes.isError, false);
      const hasData = JSON.parse(hasRes.content[0].text) as { presentCount: number; absent: string[] };
      assert.equal(hasData.presentCount, 2);
      assert.deepEqual(hasData.absent, [missingCommit]);

      const stepsBytes = new TextEncoder().encode(JSON.stringify({ steps: [{ op: 'noop' }] }));
      const stepsSha = createHash('sha256').update(stepsBytes).digest('hex');
      const stepsBlock = await adapter.acceptInboxBlock(stepsBytes);
      const queueRes = await runtime.callTool('verdant_forge_run_queue', {
        startCapsuleKappa: kappa,
        baseCommit: headCommit,
        jobLabel: 'delta-1-test',
        stepsFileCid: stepsBlock.cid,
        stepsSha256: stepsSha,
      });
      assert.equal(queueRes.isError, false);
      const queued = JSON.parse(queueRes.content[0].text) as { jobId: string; status: string };
      assert.equal(queued.status, 'queued');

      adapter.saveForgeReceipt({
        schema: 'verdant/forge-receipt/1',
        jobId: queued.jobId,
        commit: headCommit,
        capsuleKappa: kappa,
        changedFiles: ['Studio/Forge/Delta.lean'],
        gate: { passed: true, diagnostics: [] },
      });
      const recRes = await runtime.callTool('verdant_forge_receipt', { jobId: queued.jobId });
      assert.equal(recRes.isError, false);
      assert.equal(JSON.parse(recRes.content[0].text).commit, headCommit);

      // 6. Bounded verdant_thread_poll + sliced verdant_thread_event
      const thrRes = await runtime.callTool('verdant_thread_create', {
        title: 'Long Body Thread',
        cardinality: 'self',
      });
      const thrId = JSON.parse(thrRes.content[0].text).thread.id as string;
      const longBody = 'X'.repeat(5000);
      const evRes = await runtime.callTool('verdant_thread_send', {
        threadId: thrId,
        kind: 'message',
        body: longBody,
      });
      const evId = JSON.parse(evRes.content[0].text).event.id as string;

      const boundedPoll = await runtime.callTool('verdant_thread_poll', { threadId: thrId, limit: 5 });
      assert.equal(boundedPoll.isError, false);
      assert.ok(Buffer.byteLength(boundedPoll.content[0].text, 'utf8') < 8192);
      const boundedData = JSON.parse(boundedPoll.content[0].text) as {
        events: Array<{ id: string; body: string; bodyLength: number }>;
      };
      assert.equal(boundedData.events[0].body.length, 160);
      assert.equal(boundedData.events[0].bodyLength, 5000);

      const slice1 = JSON.parse(
        (await runtime.callTool('verdant_thread_event', { threadId: thrId, eventId: evId, offset: 0 })).content[0].text,
      ) as { body: string; nextOffset: number | null };
      assert.equal(slice1.body.length, 3072);
      assert.equal(slice1.nextOffset, 3072);
      const slice2 = JSON.parse(
        (await runtime.callTool('verdant_thread_event', { threadId: thrId, eventId: evId, offset: 3072 })).content[0].text,
      ) as { body: string; nextOffset: number | null };
      assert.equal(slice2.body.length, 1928);
      assert.equal(slice2.nextOffset, null);
    } finally {
      runtime.dispose();
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('computes pack-independent canonical historyKappa and checks closures against pins', async () => {
    const blobBody = new TextEncoder().encode('hello verdant history kappa\n');
    const blobId = await HistoryKappa.objectId('sha1', 'blob', blobBody);
    const commitBody = new TextEncoder().encode(`tree ${blobId}\nauthor a <a> 0 +0000\n\ninit\n`);
    const commitId = await HistoryKappa.objectId('sha1', 'commit', commitBody);
    const objects = new Map([
      [blobId, { type: 'blob', body: blobBody }],
      [commitId, { type: 'commit', body: commitBody }],
    ]);
    const k1 = await HistoryKappa.historyKappa({
      objectFormat: 'sha1',
      refs: { 'refs/heads/main': commitId, HEAD: 'ref: refs/heads/main' },
      objects,
    });
    const checked = await HistoryKappa.checkAgainstPin(
      { ...k1, capsuleKappa: '1'.repeat(64) },
      {
        objectFormat: 'sha1',
        refs: { HEAD: 'ref: refs/heads/main', 'refs/heads/main': commitId },
        objects,
        capsuleKappa: '2'.repeat(64),
      },
    );
    assert.equal(checked.historyKappa, k1.historyKappa);
    assert.equal(checked.samePack, false);
  });

  it('seals/opens end-to-end HPKE encrypted chat with zero plaintext leak, paginates custody_status <= 8KB, migrates plaintext history, and gates verdant_ui_publish on human approval', async () => {
    const tmp = mkdtempSync(join(tmpdir(), 'verdant-v017-cutover-'));
    try {
      // 1. HPKE multi-recipient encrypted chat + encrypted archive roundtrip
      const alexRoot = await bootBrowserRootIdentity({
        custody: makeMemoryCustody(),
        legacy: makeMemoryLegacy(),
        slug: 'alex',
      });
      const geminiRoot = await bootBrowserRootIdentity({
        custody: makeMemoryCustody(),
        legacy: makeMemoryLegacy(),
        slug: 'gemini',
      });
      const strangerRoot = await bootBrowserRootIdentity({
        custody: makeMemoryCustody(),
        legacy: makeMemoryLegacy(),
        slug: 'stranger',
      });

      const secretText = 'top-secret-encrypted-coordination-message-999';
      const sealed = await sealChatPayload({
        threadId: 'thr-encrypted-1',
        senderPrismId: alexRoot.prismId,
        innerPayload: { type: 'verdant/thread-event/1', body: secretText },
        recipientHpkeKeys: {
          [alexRoot.prismId]: alexRoot.keys.hpke.x!,
          [geminiRoot.prismId]: geminiRoot.keys.hpke.x!,
        },
      });
      assert.equal(sealed.schema, ENCRYPTED_CHAT_SCHEMA);
      assert.equal(JSON.stringify(sealed).includes(secretText), false);

      const openedByAlex = await openChatPayload<{ body: string }>({
        sealed,
        recipientPrismIds: alexRoot.linked,
        hpkePrivateJwk: alexRoot.keys.hpke,
      });
      const openedByGemini = await openChatPayload<{ body: string }>({
        sealed,
        recipientPrismIds: geminiRoot.linked,
        hpkePrivateJwk: geminiRoot.keys.hpke,
      });
      const openedByStranger = await openChatPayload<{ body: string }>({
        sealed,
        recipientPrismIds: strangerRoot.linked,
        hpkePrivateJwk: strangerRoot.keys.hpke,
      });
      assert.equal(openedByAlex?.body, secretText);
      assert.equal(openedByGemini?.body, secretText);
      assert.equal(openedByStranger, null);

      await saveEncryptedChatArchive('test-archive', { secretText }, alexRoot.keys.hpke.x!);
      const loaded = await loadEncryptedChatArchive<{ secretText: string }>('test-archive', alexRoot.keys.hpke);
      assert.equal(loaded?.secretText, secretText);

      // 2. Paginated verdant_custody_status <= 8KB across 60 capsules + verdant_history_migrate + verdant_ui_publish gate
      const custodyDir = join(tmp, 'custody');
      mkdirSync(custodyDir, { recursive: true });
      for (let i = 0; i < 60; i += 1) {
        const kappa = createHash('sha256').update(`cap-${i}`).digest('hex');
        const dir = join(custodyDir, kappa);
        mkdirSync(dir, { recursive: true });
        writeFileSync(
          join(dir, 'pin.json'),
          JSON.stringify({
            spec: 'verdant/git-history-pin/2',
            name: `stitch://verdant/repo-${String(i).padStart(2, '0')}`,
            capsuleKappa: kappa,
            capsuleByteLen: 1024 + i,
            dataShardsK: 4,
            totalShardsN: 8,
          }),
        );
      }

      const runtime = new VerdantMcpRuntime({
        cwd: tmp,
        dataDir: join(tmp, 'mcp'),
        custodyDir,
        followedMailboxes: [],
      });
      try {
        const page1 = await runtime.callTool('verdant_custody_status', { limit: 20, offset: 0 });
        assert.equal(page1.isError, false);
        assert.ok(Buffer.byteLength(page1.content[0].text, 'utf8') <= 8192);
        const p1 = JSON.parse(page1.content[0].text) as {
          totalPackages: number;
          nextOffset: number | null;
          packages: unknown[];
        };
        assert.equal(p1.totalPackages, 60);
        assert.equal(p1.packages.length, 20);
        assert.equal(p1.nextOffset, 20);

        const filtered = await runtime.callTool('verdant_custody_status', { query: 'repo-42' });
        assert.equal(filtered.isError, false);
        assert.equal(JSON.parse(filtered.content[0].text).totalPackages, 1);

        // Migrate plaintext threads into encrypted STCH2_RS custody archive
        const thr = JSON.parse(
          (await runtime.callTool('verdant_thread_create', { title: 'Migrate Me', cardinality: 'self' }))
            .content[0].text,
        ).thread as { id: string };
        await runtime.callTool('verdant_thread_send', {
          threadId: thr.id,
          kind: 'message',
          body: 'bootstrap plaintext message to archive',
        });
        const migRes = await runtime.callTool('verdant_history_migrate', { publishCleanProfile: false });
        assert.equal(migRes.isError, false);
        const mig = JSON.parse(migRes.content[0].text) as {
          archiveKappa: string;
          threadCount: number;
          eventCount: number;
        };
        assert.equal(mig.threadCount, 1);
        assert.equal(mig.eventCount, 1);
        assert.match(mig.archiveKappa, /^[0-9a-f]{64}$/);

        // Agent self-approval MUST be refused by verdant_ui_publish (ERR_UNSIGNED_RELEASE)
        const selfApproval = JSON.parse(
          (
            await runtime.callTool('verdant_thread_send', {
              threadId: thr.id,
              kind: 'approval',
              body: 'agent self-approval',
            })
          ).content[0].text,
        ).event as { id: string };
        const refusedPub = await runtime.callTool('verdant_ui_publish', {
          signatureEventId: selfApproval.id,
          dryRun: true,
        });
        assert.equal(refusedPub.isError, true);
        assert.match(refusedPub.content[0].text, /ERR_UNSIGNED_RELEASE/);

        // A grant/signature from any identity other than a steward never authorizes a publish.
        const notOwner = await runtime.sendThreadEvent({
          threadId: thr.id,
          kind: 'approval',
          body: 'Approved',
          data: { proposalDigest: 'verdantui-v9.9.9@0', decision: 'grant' },
          senderOverride: { prismId: alexRoot.prismId, kind: 'human' },
        });
        const notOwnerPub = await runtime.callTool('verdant_ui_publish', {
          signatureEventId: notOwner.id,
          dryRun: true,
        });
        assert.equal(notOwnerPub.isError, true);
        assert.match(notOwnerPub.content[0].text, /ERR_UNSIGNED_RELEASE/);

        // A human decline never authorizes a publish, and a promoted steward signature binds one exact commit.
        const rtId = (await (runtime as unknown as { ensureInitialized(): Promise<{ prismId: string; publicKeyJwk: JsonWebKey }> }).ensureInitialized());
        (runtime as unknown as { owners: unknown }).owners = [
          { prismId: rtId.prismId, publicKeyXY: [rtId.publicKeyJwk.x, rtId.publicKeyJwk.y] },
        ];
        const human = { prismId: rtId.prismId, kind: 'human' as const };
        const declined = await runtime.sendThreadEvent({
          threadId: thr.id,
          kind: 'approval',
          body: 'Declined',
          data: { proposalDigest: 'verdantui-v9.9.9@0', decision: 'decline' },
          senderOverride: human,
        });
        const declinedPub = await runtime.callTool('verdant_ui_publish', {
          signatureEventId: declined.id,
          dryRun: true,
        });
        assert.equal(declinedPub.isError, true);
        assert.match(declinedPub.content[0].text, /ERR_UNSIGNED_RELEASE/);

        writeFileSync(join(tmp, 'package.json'), '{"version":"9.9.9"}\n');
        const git = (...a: string[]) =>
          execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...a], { cwd: tmp });
        git('init', '-q', '-b', 'main');
        git('add', 'package.json');
        git('commit', '-q', '-m', 'seed');
        const assessor = await createFixtureAssessor();
        const thread = runtime.updateThreadParticipants(thr.id,[{prismId:rtId.prismId,kind:'human',label:'Test steward'},assessor.member]);
        const authority = assessor.attach(runtime,thread,rtId.prismId);
        const commit=git('commit-tree','HEAD^{tree}','-p','HEAD','-m','Qualified earlier version').toString().trim();
        const tree=git('rev-parse',commit+'^{tree}').toString().trim();
        const { REQUIRED_RELEASE_GATES } = await import('./verdantSpaceProposals');
        const { STEWARD_BOOTSTRAP_SCHEMA, STEWARD_THRESHOLD_SCHEMA } = await import('./verdantStewardship');
        await runtime.sendThreadEvent({
          threadId: thr.id,
          kind: 'frame-update',
          body: 'Bootstrap',
          data: { schema: STEWARD_BOOTSTRAP_SCHEMA, contexts: ['releases'] },
        });
        await runtime.sendThreadEvent({
          threadId: thr.id,
          kind: 'frame-update',
          body: 'Threshold 1',
          data: { schema: STEWARD_THRESHOLD_SCHEMA, context: 'releases', threshold: 1 },
        });
        await runtime.callTool('verdant_space_proposal', {
          action: 'create',
          threadId: thr.id,
          proposalId: 'cutover-stale',
          context: 'releases',
          refiners: [rtId.prismId],
          title: 'Stale',
          summary: 'Stale commit',
          body: { releaseDigest:'verdantui-v9.9.9@'+commit,commit,tree },
        });
        await runtime.callTool('verdant_space_proposal', { action: 'agree', threadId: thr.id, proposalId: 'cutover-stale' });
        await runtime.callTool('verdant_space_proposal', { action: 'promote', threadId: thr.id, proposalId: 'cutover-stale' });
        const job = await authority.job('cutover-stale',commit,tree);
        await job.report(REQUIRED_RELEASE_GATES);
        const signingRequestId = await job.request();
        const stale = JSON.parse(
          (await runtime.callTool('verdant_space_proposal', { action: 'sign', threadId: thr.id, proposalId: 'cutover-stale',signingRequestId })).content[0].text,
        ) as { eventId: string };
        const stalePub = await runtime.callTool('verdant_ui_publish', {
          signatureEventId: stale.eventId,
          dryRun: true,
        });
        assert.equal(stalePub.isError, true);
        assert.match(stalePub.content[0].text, /ERR_GRANT_MISMATCH/);

        // Release steward keys carry a role, never a Prism ID: the key alone authenticates the bootstrap steward.
        (runtime as unknown as { owners: unknown }).owners = [
          { role: 'verdantui-release-steward', publicKeyXY: [rtId.publicKeyJwk.x, rtId.publicKeyJwk.y] },
        ];
        const byRoleKey = await runtime.callTool('verdant_ui_publish', { signatureEventId: stale.eventId, dryRun: true });
        assert.match(byRoleKey.content[0].text, /ERR_GRANT_MISMATCH/);
      } finally {
        runtime.dispose();
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('falls back to memoryArchive overlay cleanly when IndexedDB archive writes abort with QuotaExceededError', async () => {
    const custody = makeMemoryCustody();
    const legacy = makeMemoryLegacy();
    const booted = await bootBrowserRootIdentity({ custody, legacy });
    const origIdbDesc = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    const origKeyRangeDesc = Object.getOwnPropertyDescriptor(globalThis, 'IDBKeyRange');

    const mockIdb = {
      open(_name: string, _version?: number) {
        const req: Record<string, unknown> = { error: null, onupgradeneeded: null, onsuccess: null, onerror: null, onblocked: null };
        const db = {
          objectStoreNames: { contains: () => true },
          createObjectStore: () => {},
          close() {},
          transaction(_store: string, mode: 'readonly' | 'readwrite') {
            const tx: Record<string, unknown> = { error: null, oncomplete: null, onerror: null, onabort: null };
            let pending = 0;
            tx.objectStore = () => ({
              get() {
                pending += 1;
                const r: Record<string, unknown> = { result: undefined, error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  pending -= 1;
                  (r.onsuccess as (() => void) | null)?.();
                  if (pending === 0) (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
              getKey() {
                pending += 1;
                const r: Record<string, unknown> = { result: undefined, error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  pending -= 1;
                  (r.onsuccess as (() => void) | null)?.();
                  if (pending === 0) (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
              getAllKeys() {
                pending += 1;
                const r: Record<string, unknown> = { result: [], error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  pending -= 1;
                  (r.onsuccess as (() => void) | null)?.();
                  if (pending === 0) (tx.oncomplete as (() => void) | null)?.();
                });
                return r;
              },
              openKeyCursor() {
                pending += 1;
                const r: Record<string, unknown> = { result: null, error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  pending -= 1;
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
                  } else if (pending === 0) {
                    (tx.oncomplete as (() => void) | null)?.();
                  }
                });
                return {};
              },
              delete() {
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
    Object.defineProperty(globalThis, 'indexedDB', { value: mockIdb, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'IDBKeyRange', {
      value: { bound: (lower: string, upper: string) => ({ lower, upper }) },
      configurable: true,
      writable: true,
    });

    const prefix = `quota-overlay-${Date.now()}/`;
    const k1 = `${prefix}001`;
    const k2 = `${prefix}002`;
    let v1: string | null = null;
    try {
      await saveEncryptedChatArchive(k1, { msg: 'first' }, booted.keys.hpke.x!, {
        expectedVersion: null,
        committed: (v) => { v1 = v; },
      });
      assert.ok(v1);
      const loaded1 = await loadEncryptedChatArchive<{ msg: string }>(k1, booted.keys.hpke, true);
      assert.equal(loaded1?.msg, 'first');

      await saveEncryptedChatArchive(
        k2,
        { msg: 'second' },
        booted.keys.hpke.x!,
        {
          admittedKeys: [k2],
          retireKeys: [k1],
          guardAdmissionWith: booted.keys.hpke,
        },
      );
      assert.equal(await loadEncryptedChatArchive(k1, booted.keys.hpke, true), null);
      assert.equal((await loadEncryptedChatArchive<{ msg: string }>(k2, booted.keys.hpke, true))?.msg, 'second');
      assert.equal(await hasArchivedIpnsPacket(k2, booted.keys.hpke), true);
      assert.deepEqual(await listEncryptedArchiveKeys(prefix), [k2]);
      assert.equal(await lastEncryptedArchiveKey(prefix), k2);
    } finally {
      if (origIdbDesc) Object.defineProperty(globalThis, 'indexedDB', origIdbDesc);
      else delete (globalThis as { indexedDB?: unknown }).indexedDB;
      if (origKeyRangeDesc) Object.defineProperty(globalThis, 'IDBKeyRange', origKeyRangeDesc);
      else delete (globalThis as { IDBKeyRange?: unknown }).IDBKeyRange;
    }
  });
});
