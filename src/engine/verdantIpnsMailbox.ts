/**
 * Verdant Public-IPFS IPNS V2 Mailbox Client (`src/engine/verdantIpnsMailbox.ts`)
 *
 * Works identically in BOTH the browser host (VerdantUI — `delegated-ipfs.dev` serves
 * `Access-Control-Allow-Origin: *` on both GET and PUT!) and the MCP host (`verdant-mcp`),
 * requiring ZERO central servers, ZERO `ntfy.sh`, ZERO GitHub, and ZERO router changes:
 *
 *   - Persists an Ed25519 IPNS keypair (`k51…`) and monotonic `sequence` counter.
 *   - Publishes signed `verdant/envelope/2` records embedded inside `/ipfs/bafkq…`
 *     identity-hash CIDv1 values inside compact V2-only IPNS records (`PUT /routing/v1/ipns/<name>`).
 *   - Before overwriting `seq N` with `seq N+1`, archives `seq N` to an immutable V2-only
 *     IPNS part and includes `prev: { seq, id, digest, sha256, parts }` inside `seq N+1`
 *     so offline readers recover every missed envelope by walking `prev` links.
 *   - Polls any set of peer `k51…` mailboxes, walks `prev` links back to previously seen
 *     envelopes, verifies BOTH Ed25519 IPNS V2 and inner P-256/BLAKE3 `verdant/envelope/2`,
 *     and delivers verified envelopes chronologically.
 */

import { CHUNK, walkChunk } from '../generated/studio/history-walk.mjs';
import { verifyEnvelope as studioVerifyEnvelope } from '../generated/studio/history-envelope.mjs';
import type { PrismInstanceIdentity } from './stitchKernelCustody';
import { commitVerifiedMailboxHead, readVerifiedMailboxHead } from './verdantVerifiedMailboxHead';
import {
  createSignedEnvelopeV2,
  keyOrderConflict,
  verifyEnvelopeV2,
  type EnvelopePayloadKind,
  type VerdantEnvelopeV2,
} from './verdantEnvelopeV2';
import {
  createEd25519IpnsKeypair,
  createSignedIpnsV2Record,
  encodeIdentityCidV1,
  publishIpnsRecordDelegated,
  verifyAndDecodeIpnsV2Record,
  type Ed25519IpnsKeypair,
  type VerifiedIpnsV2Record,
} from './verdantOpenTransport';
import {
  clearGatewayCooldown,
  DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL,
  evaluateGatewayMailboxDecision,
  getGatewayCooldownRemainingMs,
  IPNS_READ_VIA_BROWSER,
  ipnsHeadReadUrl,
  ipnsRecordReadUrl,
  isGatewayRateLimited,
  markGatewayRateLimited,
  normalizeTransportRouteUrl,
  raceGatewaysForNewestIpnsRecord,
  resolveBootstrapIpnsWriteRoutes,
  selectEligibleIpnsWriters,
  TransportFailureError,
  type GatewayMailboxDecision,
  type SignedTransportRoute,
} from './verdantGatewayRegistry';
import {
  bootBrowserRootIdentity,
  isNonFatalCustodyStorageError,
  updateRootMailboxProgress,
} from './verdantRootIdentity';

export const DEFAULT_IPNS_ROUTING_URL = DEFAULT_BOOTSTRAP_IPNS_ROUTING_URL;

/**
 * Release-verification material for the VerdantUI release steward role: public P-256 keys only.
 * No person's Prism ID, mailbox, label or discovery profile ships in any asset; peers are learned
 * only through shares, invites and the members of threads a node holds.
 */
export const RELEASE_STEWARD_KEYS: ReadonlyArray<{
  readonly role: 'verdantui-release-steward';
  readonly publicKeyXY: readonly [string, string];
}> = Object.freeze([
  {
    role: 'verdantui-release-steward',
    publicKeyXY: ['uBtD5UjZQyIbiVXBH0_qRVCDGnXhv6efSEo7okP67_I', 'yuIYL0qt0WCuwx7hO7zzKva2WUM-thtxaj8Lmm0WWV4'],
  },
]);

export interface IpnsPartRef {
  readonly ipns: string;
  readonly bytes: number;
  readonly sha256: string;
}

export interface IpnsPrevLocator {
  readonly seq: number;
  readonly id: string;
  readonly digest: string;
  readonly sha256: string;
  readonly parts: readonly IpnsPartRef[];
}

export interface PersistedIpnsMailboxState {
  readonly schema: 'verdant/ipns-mailbox-state/1';
  readonly keypair: Ed25519IpnsKeypair;
  readonly sequence: number;
  readonly lastEnvelopeJson?: string;
  readonly lastEnvelopeId?: string;
  readonly lastEnvelopeDigest?: string;
}

export interface IpnsMailboxPollResult {
  readonly ipnsName: string;
  readonly headSeq: number;
  readonly envelopes: readonly VerdantEnvelopeV2[];
  readonly recoveredFromPrev: number;
  readonly refused: readonly string[];
}

const CHUNK_BYTES = 4800;
const te = new TextEncoder();
const td = new TextDecoder();

async function sha256HexBytes(bytes: Uint8Array): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new Error('refused: WebCrypto SubtleCrypto unavailable');
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const digest = new Uint8Array(await subtle.digest('SHA-256', buf));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}

export interface SignedIpnsPartArtifact {
  readonly ipnsName: string;
  readonly recordBytes: Uint8Array;
  readonly role: 'prev' | 'part';
  readonly partRef: IpnsPartRef;
}

export interface PreparedIpnsEnvelopeBundle {
  readonly idempotencyKey: string;
  readonly ipnsName: string;
  readonly seq: number;
  readonly envelope: VerdantEnvelopeV2;
  readonly envJson: string;
  readonly recordBytes: Uint8Array;
  readonly signedDependencies: readonly SignedIpnsPartArtifact[];
  readonly prev?: IpnsPrevLocator;
}

/** Pre-signs immutable V2-only IPNS parts once so failover/retry sends bit-identical bytes across writers. */
export async function prepareV2OnlyPartsSigned(
  bytes: Uint8Array,
  role: 'prev' | 'part' = 'part',
): Promise<{
  readonly sha256: string;
  readonly parts: readonly IpnsPartRef[];
  readonly signedRecords: readonly SignedIpnsPartArtifact[];
}> {
  const parts: IpnsPartRef[] = [];
  const signedRecords: SignedIpnsPartArtifact[] = [];
  for (let off = 0; off < bytes.byteLength; off += CHUNK_BYTES) {
    const slice = bytes.subarray(off, Math.min(bytes.byteLength, off + CHUNK_BYTES));
    const kp = await createEd25519IpnsKeypair();
    const cid = encodeIdentityCidV1(slice);
    const rec = await createSignedIpnsV2Record({
      privateKeyJwk: kp.privateKeyJwk,
      value: `/ipfs/${cid}`,
      sequence: 1,
      ttlMs: 300_000,
      validityMs: 48 * 3600_000,
      v2Only: true,
    });
    const partRef: IpnsPartRef = {
      ipns: kp.ipnsName,
      bytes: slice.byteLength,
      sha256: await sha256HexBytes(slice),
    };
    parts.push(partRef);
    signedRecords.push({
      ipnsName: kp.ipnsName,
      recordBytes: rec,
      role,
      partRef,
    });
  }
  return { sha256: await sha256HexBytes(bytes), parts, signedRecords };
}

export async function publishV2OnlyParts(
  routingUrl: string,
  bytes: Uint8Array,
  fetchImpl: typeof fetch,
  opts?: { readonly throttleScope?: string; readonly maxAttempts?: number; readonly nowMs?: number },
): Promise<{ readonly sha256: string; readonly parts: readonly IpnsPartRef[]; readonly signedRecords: readonly SignedIpnsPartArtifact[] }> {
  const prepared = await prepareV2OnlyPartsSigned(bytes, 'part');
  for (const dep of prepared.signedRecords) {
    await publishIpnsRecordDelegated(routingUrl, dep.ipnsName, dep.recordBytes, fetchImpl, {
      stage: 'dependency-put',
      throttleScope: opts?.throttleScope,
      maxAttempts: opts?.maxAttempts,
      nowMs: opts?.nowMs,
    });
  }
  return prepared;
}

/**
 * Largest envelope carried inline in a mailbox head. A larger payload (for example a chat
 * event HPKE-sealed to every member) is addressed by its sha256 instead: its bytes go to
 * immutable V2-only parts and the head carries only `relayPayloadRef`, so the head always
 * fits the IPNS record limit (IPNS spec: records over 10 KiB are invalid; the delegated
 * router refuses well below that once the value is embedded).
 */
export const MAX_INLINE_ENVELOPE_BYTES = 3000;

export interface RelayPayloadRef {
  readonly sha256: string;
  readonly bytes: number;
  readonly parts: readonly IpnsPartRef[];
}

/**
 * Reads one immutable part record. A shared cache can hold a copy of the read URL that was stored without
 * Access-Control-Allow-Origin (a read made without an Origin header), which a browser cannot read. The part is
 * immutable and verified by its own key, so a failed read is retried once under a fresh cache key.
 */
export async function fetchPartRecord(
  route: string | IpnsReadGateway,
  ipnsName: string,
  fetchImpl: typeof fetch,
  via: string = IPNS_READ_VIA_BROWSER,
  nowMs: number = Date.now(),
): Promise<Uint8Array | null> {
  const routingBase = (typeof route === 'string' ? route : route.url).replace(/\/+$/, '');
  if (isGatewayRateLimited(routingBase, nowMs)) {
    return null;
  }
  const plain = typeof route !== 'string' && route.kind === 'trustless-gateway'
    ? `${routingBase}/ipns/${encodeURIComponent(ipnsName)}?format=ipns-record`
    : ipnsRecordReadUrl(routingBase, ipnsName, via);
  for (const url of [plain, `${plain}&r=${nowMs.toString(36)}`]) {
    try {
      const res = await fetchImpl(url, {
        headers: { Accept: 'application/vnd.ipfs.ipns-record' },
        cache: 'no-store',
      });
      if (res.status === 429) {
        markGatewayRateLimited(routingBase, res.headers?.get?.('Retry-After') ?? null, nowMs);
        return null;
      }
      if (!res.ok) continue;
      clearGatewayCooldown(routingBase);
      const dec = await verifyAndDecodeIpnsV2Record(ipnsName, new Uint8Array(await res.arrayBuffer()));
      if (dec.ok && dec.embeddedBytes) return dec.embeddedBytes;
    } catch {
      // network or CORS failure: try the fresh cache key
    }
  }
  return null;
}

/** Reads and verifies kappa-addressed parts (each part's size and sha256, then the whole). */
export async function readVerifiedParts(
  routingUrl: string | readonly IpnsReadGateway[],
  ref: { readonly sha256: string; readonly parts: readonly IpnsPartRef[] },
  fetchImpl: typeof fetch,
  via: string = IPNS_READ_VIA_BROWSER,
): Promise<Uint8Array | null> {
  const routes = typeof routingUrl === 'string' ? [routingUrl] : routingUrl;
  const chunks: Uint8Array[] = [];
  for (const part of ref.parts) {
    let verified: Uint8Array | null = null;
    for (const route of routes) {
      const bytes = await fetchPartRecord(route, part.ipns, fetchImpl, via);
      if (bytes && bytes.byteLength === part.bytes && (await sha256HexBytes(bytes)) === part.sha256) {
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
  return (await sha256HexBytes(whole)) === ref.sha256 ? whole : null;
}

/**
 * The relay payload of a verified envelope: inline `relayPayload`, or the bytes named by
 * `relayPayloadRef` (signed inside the envelope, so the reference fixes the content).
 */
export async function resolveRelayPayload<T = unknown>(
  envelope: VerdantEnvelopeV2,
  routingUrl: string,
  fetchImpl: typeof fetch,
  via: string = IPNS_READ_VIA_BROWSER,
): Promise<T | undefined> {
  const p = envelope.payload as { relayPayload?: T; relayPayloadRef?: RelayPayloadRef } | undefined;
  if (p?.relayPayload !== undefined) return p.relayPayload;
  const ref = p?.relayPayloadRef;
  if (!ref || typeof ref.sha256 !== 'string' || !Array.isArray(ref.parts) || ref.parts.length === 0) {
    return undefined;
  }
  const bytes = await readVerifiedParts(routingUrl, ref, fetchImpl, via);
  if (!bytes) return undefined;
  try {
    return JSON.parse(td.decode(bytes)) as T;
  } catch {
    return undefined;
  }
}

/** Bound on kept unresolved envelopes per tab (far above one poll's traffic). */
const MAX_UNRESOLVED_RELAY = 4096;

export interface IpnsReadGateway {
  readonly url: string;
  readonly kind?: 'delegated-routing' | 'trustless-gateway';
}

export type MailboxReservationState = 'reserved' | 'prepared' | 'publishing' | 'unknown';

export interface SerializedSignedDependency {
  readonly ipnsName: string;
  readonly recordBase64: string;
  readonly role: 'prev' | 'part';
  readonly partRef: IpnsPartRef;
}

export interface MailboxHeadReservation {
  readonly schema: 'verdant/mailbox-head-reservation/1';
  readonly mailboxId: string;
  readonly reservationId: string;
  readonly fenceToken: number;
  readonly writerId: string;
  readonly eventId: string;
  readonly threadId?: string;
  readonly originalAudience?: readonly string[];
  readonly destinationKeyId?: string;
  readonly verifiedParentSeq: number;
  readonly verifiedParentEnvelopeId?: string;
  readonly verifiedParentEnvelopeDigest?: string;
  readonly verifiedParentEnvelopeJson?: string;
  readonly nextSequence: number;
  readonly envelopeId?: string;
  readonly envelopeDigest?: string;
  readonly envelopeJson?: string;
  readonly candidateRecordBase64?: string;
  readonly signedDependencies?: readonly SerializedSignedDependency[];
  readonly prev?: IpnsPrevLocator;
  readonly state: MailboxReservationState;
  readonly outcomeUnknown: boolean;
  readonly updatedAt: string;
}

export interface MailboxCheckpoint {
  readonly schema: 'verdant/mailbox-checkpoint/1';
  readonly mailboxId: string;
  readonly sequence: number;
  readonly fenceToken: number;
  readonly envelopeId: string;
  readonly digest: string;
  readonly envelopeJson: string;
  readonly updatedAt: string;
}

export interface MailboxReservationStore {
  runLocked<T>(mailboxId: string, fn: () => Promise<T>): Promise<T>;
  loadReservation(mailboxId: string): Promise<MailboxHeadReservation | null>;
  saveReservation(
    reservation: MailboxHeadReservation,
    opts?: { readonly expectedFenceToken?: number },
  ): Promise<MailboxHeadReservation>;
  acquireReservation(params: {
    readonly mailboxId: string;
    readonly eventId: string;
    readonly writerId: string;
    readonly threadId?: string;
    readonly originalAudience?: readonly string[];
    readonly destinationKeyId?: string;
  }): Promise<{
    readonly status: 'acquired' | 'resumed' | 'other-reserved';
    readonly reservation: MailboxHeadReservation;
  }>;
  fenceReservation(params: {
    readonly mailboxId: string;
    readonly eventId: string;
    readonly writerId: string;
    readonly expectedFenceToken: number;
  }): Promise<MailboxHeadReservation>;
  commitCheckpointAndRelease(params: {
    readonly mailboxId: string;
    readonly reservationId: string;
    readonly fenceToken: number;
    readonly sequence: number;
    readonly envelopeId: string;
    readonly digest: string;
    readonly envelopeJson: string;
  }): Promise<MailboxCheckpoint>;
  releaseReservation?(mailboxId: string, reservationId: string, fenceToken: number): Promise<void>;
  loadCheckpoint(mailboxId: string): Promise<MailboxCheckpoint | null>;
  saveCheckpoint(checkpoint: MailboxCheckpoint): Promise<void>;
  /** Tracks live in-flight publication turns in-process so competing events can await turn settlement cleanly. */
  waitForActiveTurn?(mailboxId: string): Promise<boolean>;
  beginActiveTurn?(mailboxId: string): () => void;
}

function encodeBytesBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64');
  }
  let bin = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

function decodeBytesBase64(b64: string): Uint8Array {
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(b64, 'base64'));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export class MemoryMailboxReservationStore implements MailboxReservationStore {
  private readonly locks = new Map<string, Promise<unknown>>();
  private readonly reservations = new Map<string, MailboxHeadReservation>();
  private readonly checkpoints = new Map<string, MailboxCheckpoint>();
  private readonly highestFences = new Map<string, number>();
  private readonly activeTurns = new Map<string, { promise: Promise<void>; resolve: () => void }>();

  constructor(private readonly persistPrefix?: string) {}

  private storageGet(key: string): string | null {
    if (!this.persistPrefix || typeof window === 'undefined' || !window.localStorage) return null;
    try {
      return window.localStorage.getItem(`${this.persistPrefix}:${key}`);
    } catch {
      return null;
    }
  }

  private storageSet(key: string, val: string): void {
    if (!this.persistPrefix || typeof window === 'undefined' || !window.localStorage) return;
    try {
      window.localStorage.setItem(`${this.persistPrefix}:${key}`, val);
    } catch {
      // Non-fatal
    }
  }

  private storageRemove(key: string): void {
    if (!this.persistPrefix || typeof window === 'undefined' || !window.localStorage) return;
    try {
      window.localStorage.removeItem(`${this.persistPrefix}:${key}`);
    } catch {
      // Non-fatal
    }
  }

  private nextFenceToken(mailboxId: string): number {
    const rawStored = this.storageGet(`fence:${mailboxId}`);
    const storedFence = rawStored ? Number(rawStored) || 0 : 0;
    const prev = Math.max(this.highestFences.get(mailboxId) ?? 0, storedFence);
    const next = prev + 1;
    this.highestFences.set(mailboxId, next);
    this.storageSet(`fence:${mailboxId}`, String(next));
    return next;
  }

  async runLocked<T>(mailboxId: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.locks.get(mailboxId) ?? Promise.resolve();
    const runViaLock = async () => fn();
    const run = prev.then(() => {
      const navLocks = (globalThis as { navigator?: { locks?: { request?: (name: string, cb: () => Promise<T>) => Promise<T> } } }).navigator?.locks;
      if (this.persistPrefix && navLocks && typeof navLocks.request === 'function') {
        return navLocks.request(`${this.persistPrefix}:lock:${mailboxId}`, runViaLock);
      }
      return runViaLock();
    });
    const tail = run.then(
      () => undefined,
      () => undefined,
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

  async loadReservation(mailboxId: string): Promise<MailboxHeadReservation | null> {
    const mem = this.reservations.get(mailboxId);
    if (mem) return mem;
    const raw = this.storageGet(`res:${mailboxId}`);
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as MailboxHeadReservation;
      if (parsed?.schema === 'verdant/mailbox-head-reservation/1') {
        this.reservations.set(mailboxId, parsed);
        return parsed;
      }
    } catch {
      // Ignore corrupt entry
    }
    return null;
  }

  async saveReservation(
    reservation: MailboxHeadReservation,
    opts?: { readonly expectedFenceToken?: number },
  ): Promise<MailboxHeadReservation> {
    const existing = await this.loadReservation(reservation.mailboxId);
    if (
      opts?.expectedFenceToken !== undefined &&
      existing &&
      existing.fenceToken !== opts.expectedFenceToken
    ) {
      throw new Error(
        `refused ERR_STALE_FENCE_TOKEN: expected fence ${opts.expectedFenceToken}, active fence ${existing.fenceToken}`,
      );
    }
    const maxKnownFence = Math.max(
      this.highestFences.get(reservation.mailboxId) ?? 0,
      Number(this.storageGet(`fence:${reservation.mailboxId}`) ?? '0') || 0,
    );
    if (opts?.expectedFenceToken !== undefined && opts.expectedFenceToken < maxKnownFence) {
      throw new Error(
        `refused ERR_STALE_FENCE_TOKEN: fence ${opts.expectedFenceToken} superseded by ${maxKnownFence}`,
      );
    }
    this.highestFences.set(reservation.mailboxId, Math.max(maxKnownFence, reservation.fenceToken));
    this.storageSet(`fence:${reservation.mailboxId}`, String(Math.max(maxKnownFence, reservation.fenceToken)));
    const next: MailboxHeadReservation = { ...reservation, updatedAt: new Date().toISOString() };
    this.reservations.set(reservation.mailboxId, next);
    this.storageSet(`res:${reservation.mailboxId}`, JSON.stringify(next));
    return next;
  }

  async acquireReservation(params: {
    readonly mailboxId: string;
    readonly eventId: string;
    readonly writerId: string;
    readonly threadId?: string;
    readonly originalAudience?: readonly string[];
    readonly destinationKeyId?: string;
  }): Promise<{
    readonly status: 'acquired' | 'resumed' | 'other-reserved';
    readonly reservation: MailboxHeadReservation;
  }> {
    return this.runLocked(params.mailboxId, async () => {
      const existing = await this.loadReservation(params.mailboxId);
      if (existing) {
        if (existing.eventId !== params.eventId) {
          return { status: 'other-reserved', reservation: existing };
        }
        return { status: 'resumed', reservation: existing };
      }
      const checkpoint = await this.loadCheckpoint(params.mailboxId);
      const fenceToken = this.nextFenceToken(params.mailboxId);
      const created: MailboxHeadReservation = {
        schema: 'verdant/mailbox-head-reservation/1',
        mailboxId: params.mailboxId,
        reservationId: `rsv-${fenceToken}-${params.eventId.slice(0, 16)}`,
        fenceToken,
        writerId: params.writerId,
        eventId: params.eventId,
        ...(params.threadId ? { threadId: params.threadId } : {}),
        ...(params.originalAudience ? { originalAudience: [...params.originalAudience] } : {}),
        ...(params.destinationKeyId ? { destinationKeyId: params.destinationKeyId } : {}),
        verifiedParentSeq: checkpoint?.sequence ?? 0,
        ...(checkpoint?.envelopeId ? { verifiedParentEnvelopeId: checkpoint.envelopeId } : {}),
        ...(checkpoint?.digest ? { verifiedParentEnvelopeDigest: checkpoint.digest } : {}),
        ...(checkpoint?.envelopeJson ? { verifiedParentEnvelopeJson: checkpoint.envelopeJson } : {}),
        nextSequence: (checkpoint?.sequence ?? 0) + 1,
        state: 'reserved',
        outcomeUnknown: false,
        updatedAt: new Date().toISOString(),
      };
      await this.saveReservation(created);
      return { status: 'acquired', reservation: created };
    });
  }

  async fenceReservation(params: {
    readonly mailboxId: string;
    readonly eventId: string;
    readonly writerId: string;
    readonly expectedFenceToken: number;
  }): Promise<MailboxHeadReservation> {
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
          `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.expectedFenceToken}, active fence ${existing.fenceToken}`,
        );
      }
      const nextFence = this.nextFenceToken(params.mailboxId);
      const fenced: MailboxHeadReservation = {
        ...existing,
        fenceToken: nextFence,
        writerId: params.writerId,
        candidateRecordBase64: undefined,
        signedDependencies: undefined,
        prev: undefined,
        envelopeId: undefined,
        envelopeDigest: undefined,
        envelopeJson: undefined,
        outcomeUnknown: false,
        state: 'reserved',
        updatedAt: new Date().toISOString(),
      };
      return this.saveReservation(fenced);
    });
  }

  async commitCheckpointAndRelease(params: {
    readonly mailboxId: string;
    readonly reservationId: string;
    readonly fenceToken: number;
    readonly sequence: number;
    readonly envelopeId: string;
    readonly digest: string;
    readonly envelopeJson: string;
  }): Promise<MailboxCheckpoint> {
    return this.runLocked(params.mailboxId, async () => {
      const existing = await this.loadReservation(params.mailboxId);
      if (!existing || existing.reservationId !== params.reservationId) {
        throw new Error(`refused ERR_RESERVATION_MISMATCH: cannot commit released or foreign reservation`);
      }
      if (existing.fenceToken !== params.fenceToken) {
        throw new Error(
          `refused ERR_STALE_FENCE_TOKEN: expected fence ${params.fenceToken}, active fence ${existing.fenceToken}`,
        );
      }
      const prevCp = await this.loadCheckpoint(params.mailboxId);
      const nextCp: MailboxCheckpoint = {
        schema: 'verdant/mailbox-checkpoint/1',
        mailboxId: params.mailboxId,
        sequence: Math.max(prevCp?.sequence ?? 0, params.sequence),
        fenceToken: params.fenceToken,
        envelopeId: params.envelopeId,
        digest: params.digest,
        envelopeJson: params.envelopeJson,
        updatedAt: new Date().toISOString(),
      };
      await this.saveCheckpoint(nextCp);
      this.reservations.delete(params.mailboxId);
      this.storageRemove(`res:${params.mailboxId}`);
      return nextCp;
    });
  }

  async releaseReservation(mailboxId: string, reservationId: string, fenceToken: number): Promise<void> {
    return this.runLocked(mailboxId, async () => {
      const existing = await this.loadReservation(mailboxId);
      if (
        !existing ||
        existing.reservationId !== reservationId ||
        existing.fenceToken !== fenceToken ||
        existing.state !== 'reserved' ||
        existing.candidateRecordBase64 ||
        existing.outcomeUnknown
      ) {
        return;
      }
      this.reservations.delete(mailboxId);
      this.storageRemove(`res:${mailboxId}`);
    });
  }

  async loadCheckpoint(mailboxId: string): Promise<MailboxCheckpoint | null> {
    const mem = this.checkpoints.get(mailboxId);
    if (mem) return mem;
    const raw = this.storageGet(`cp:${mailboxId}`);
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as MailboxCheckpoint;
      if (parsed?.schema === 'verdant/mailbox-checkpoint/1') {
        this.checkpoints.set(mailboxId, parsed);
        return parsed;
      }
    } catch {
      // Ignore corrupt entry
    }
    return null;
  }

  async saveCheckpoint(checkpoint: MailboxCheckpoint): Promise<void> {
    const prev = await this.loadCheckpoint(checkpoint.mailboxId);
    if (prev && prev.sequence > checkpoint.sequence) return;
    this.checkpoints.set(checkpoint.mailboxId, checkpoint);
    this.storageSet(`cp:${checkpoint.mailboxId}`, JSON.stringify(checkpoint));
  }

  async waitForActiveTurn(mailboxId: string): Promise<boolean> {
    const active = this.activeTurns.get(mailboxId);
    if (!active) return false;
    await active.promise;
    return true;
  }

  beginActiveTurn(mailboxId: string): () => void {
    let resolveFn = () => {};
    const promise = new Promise<void>((res) => {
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
}

export function createMemoryMailboxReservationStore(): MailboxReservationStore {
  return new MemoryMailboxReservationStore();
}

const DEFAULT_BROWSER_MAILBOX_RESERVATION_STORE = new MemoryMailboxReservationStore('verdant:mbx:v1');

export function getDefaultBrowserMailboxReservationStore(): MailboxReservationStore {
  return DEFAULT_BROWSER_MAILBOX_RESERVATION_STORE;
}

export class VerdantIpnsMailboxClient {
  private _routingUrl: string;
  get routingUrl(): string {
    return this._routingUrl;
  }
  private readonly via: string;
  private readonly fetchImpl: typeof fetch;
  private readGateways: readonly IpnsReadGateway[] | null = null;
  private explicitWriteRoutes: readonly SignedTransportRoute[] | null = null;
  private readonly nowMsFn: () => number;
  private readonly randomFn?: () => number;
  private readonly sleepImpl?: (ms: number) => Promise<void>;
  private readonly putMaxAttempts?: number;
  private readonly writerId: string;
  private reservationStore: MailboxReservationStore;
  private state: PersistedIpnsMailboxState | null = null;
  private readonly usesInjectedState: boolean;
  private readonly seenDigestsByPeer = new Map<string, Set<string>>();
  private readonly lastSeqByPeer = new Map<string, number>();
  /** Where an unfinished `prev` walk stopped, per peer mailbox, so the next poll resumes it. */
  private readonly resumePrevByPeer = new Map<string, IpnsPrevLocator>();
  private readonly cachedHeadBytesByPeer = new Map<string, Uint8Array>();
  /** Verified envelopes whose referenced payload parts could not be read yet, by digest. */
  private readonly unresolvedRelay = new Map<string, VerdantEnvelopeV2>();
  private publishQueue: Promise<unknown> = Promise.resolve();

  constructor(opts?: {
    readonly routingUrl?: string;
    readonly routingUrls?: readonly string[];
    readonly writeRoutes?: readonly (string | SignedTransportRoute)[];
    readonly readGateways?: readonly IpnsReadGateway[];
    readonly fetchImpl?: typeof fetch;
    readonly initialState?: PersistedIpnsMailboxState;
    /** Read cache key: browsers use the default; a host reader passes IPNS_READ_VIA_HOST. */
    readonly via?: string;
    readonly nowMsFn?: () => number;
    readonly randomFn?: () => number;
    readonly sleepImpl?: (ms: number) => Promise<void>;
    readonly putMaxAttempts?: number;
    readonly reservationStore?: MailboxReservationStore;
    readonly writerId?: string;
  }) {
    this.via = opts?.via ?? IPNS_READ_VIA_BROWSER;
    const initialRoutes = opts?.writeRoutes ?? opts?.routingUrls;
    const normalizedInitial =
      initialRoutes && initialRoutes.length > 0
        ? initialRoutes.map((r) =>
            typeof r === 'string'
              ? {
                  id: `writer-${normalizeTransportRouteUrl(r)}`,
                  url: normalizeTransportRouteUrl(r),
                  kind: 'delegated-routing' as const,
                  operations: ['ipns:read' as const, 'ipns:write' as const],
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
                  policyAllowed: true,
                }
              : { ...r, url: normalizeTransportRouteUrl(r.url) },
          )
        : null;
    this.explicitWriteRoutes = normalizedInitial;
    const firstWriteUrl = normalizedInitial?.[0]?.url;
    this._routingUrl = (opts?.routingUrl || firstWriteUrl || DEFAULT_IPNS_ROUTING_URL).replace(/\/+$/, '');
    this.fetchImpl = opts?.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.usesInjectedState = Boolean(opts?.initialState);
    this.nowMsFn = opts?.nowMsFn ?? (() => Date.now());
    this.randomFn = opts?.randomFn;
    this.sleepImpl = opts?.sleepImpl;
    this.putMaxAttempts = opts?.putMaxAttempts;
    this.reservationStore = opts?.reservationStore ?? getDefaultBrowserMailboxReservationStore();
    this.writerId = opts?.writerId ?? `browser-${Math.random().toString(16).slice(2, 10)}`;
    if (opts?.readGateways && opts.readGateways.length > 0) {
      this.readGateways = [...opts.readGateways];
    }
    if (opts?.initialState) {
      this.state = opts.initialState;
    }
  }

  /** See `resolveRelayPayload`: inline payload, or the kappa-addressed parts it names across eligible read gateways. */
  async resolveRelayPayload<T = unknown>(envelope: VerdantEnvelopeV2): Promise<T | undefined> {
    const p = envelope.payload as { relayPayload?: T; relayPayloadRef?: unknown } | undefined;
    if (p && 'relayPayload' in p && p.relayPayload !== undefined) return p.relayPayload;
    const candidates = Array.from(
      new Set([
        ...(this.readGateways ?? []).map((g) => g.url.replace(/\/+$/, '')),
        this.routingUrl.replace(/\/+$/, ''),
      ]),
    ).filter(Boolean);
    for (const gw of candidates) {
      const resolved = await resolveRelayPayload<T>(envelope, gw, this.fetchImpl, this.via);
      if (resolved !== undefined) return resolved;
    }
    return undefined;
  }

  /**
   * Resolves a polled envelope's payload. An envelope whose referenced parts cannot be read yet is kept, so
   * the poll cursor moving past it never loses it: `retryUnresolvedRelayPayloads` returns it once its parts
   * read, exactly once.
   */
  async resolveRelayPayloadOrKeep<T = unknown>(envelope: VerdantEnvelopeV2): Promise<T | undefined> {
    this.unresolvedRelay.delete(envelope.digest);
    const resolved = await this.resolveRelayPayload<T>(envelope);
    const p = envelope.payload as { relayPayloadRef?: unknown } | undefined;
    if (resolved === undefined && p?.relayPayloadRef) {
      if (this.unresolvedRelay.size >= MAX_UNRESOLVED_RELAY) {
        const oldest = this.unresolvedRelay.keys().next().value;
        if (oldest !== undefined) this.unresolvedRelay.delete(oldest);
      }
      this.unresolvedRelay.set(envelope.digest, envelope);
    }
    return resolved;
  }

  /** Envelopes whose payload parts could not be read yet, oldest first. */
  unresolvedRelayEnvelopes(): readonly VerdantEnvelopeV2[] {
    return [...this.unresolvedRelay.values()];
  }

  /** Retries every kept envelope; returns those that now resolve (each once) and keeps the rest. */
  async retryUnresolvedRelayPayloads<T = unknown>(alreadyArchived?: (envelope: VerdantEnvelopeV2) => Promise<boolean>): Promise<Array<{ envelope: VerdantEnvelopeV2; relayPayload: T }>> {
    const out: Array<{ envelope: VerdantEnvelopeV2; relayPayload: T }> = [];
    for (const [digest, envelope] of [...this.unresolvedRelay]) {
      if (alreadyArchived && await alreadyArchived(envelope)) {
        this.unresolvedRelay.delete(digest);
        continue;
      }
      const relayPayload = await this.resolveRelayPayload<T>(envelope);
      if (relayPayload !== undefined) {
        this.unresolvedRelay.delete(digest);
        out.push({ envelope, relayPayload });
      }
    }
    return out;
  }

  setRoutingUrl(routingUrl: string): void {
    this._routingUrl = (routingUrl || DEFAULT_IPNS_ROUTING_URL).replace(/\/+$/, '');
  }

  setWriteRoutes(routes: readonly (string | SignedTransportRoute)[] | null): void {
    if (!routes || routes.length === 0) {
      this.explicitWriteRoutes = null;
      return;
    }
    this.explicitWriteRoutes = routes.map((r, idx) =>
      typeof r === 'string'
        ? {
            id: `writer-${idx}-${normalizeTransportRouteUrl(r)}`,
            url: normalizeTransportRouteUrl(r),
            kind: 'delegated-routing',
            operations: ['ipns:read', 'ipns:write'],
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
            policyAllowed: true,
          }
        : { ...r, url: normalizeTransportRouteUrl(r.url) },
    );
    if (this.explicitWriteRoutes[0]?.url) {
      this._routingUrl = this.explicitWriteRoutes[0].url;
    }
  }

  getWriteRoutes(): readonly SignedTransportRoute[] {
    if (this.explicitWriteRoutes && this.explicitWriteRoutes.length > 0) {
      return this.explicitWriteRoutes;
    }
    if (this._routingUrl && this._routingUrl !== DEFAULT_IPNS_ROUTING_URL) {
      return [
        {
          id: `writer-${this._routingUrl}`,
          url: this._routingUrl,
          kind: 'delegated-routing',
          operations: ['ipns:read', 'ipns:write'],
          failureDomain: (() => {
            try {
              return `host:${new URL(this._routingUrl).hostname.toLowerCase()}`;
            } catch {
              return this._routingUrl;
            }
          })(),
          throttleScope: (() => {
            try {
              return `scope:${new URL(this._routingUrl).origin.toLowerCase()}`;
            } catch {
              return `scope:${this._routingUrl.toLowerCase()}`;
            }
          })(),
          evidencedWrite: true,
          authorized: true,
          policyAllowed: true,
        },
      ];
    }
    return resolveBootstrapIpnsWriteRoutes([this._routingUrl]);
  }

  setReadGateways(gateways: readonly IpnsReadGateway[]): void {
    this.readGateways = gateways.length > 0 ? [...gateways] : null;
  }

  setReservationStore(store: MailboxReservationStore): void {
    this.reservationStore = store;
  }

  getReservationStore(): MailboxReservationStore {
    return this.reservationStore;
  }

  async ensureMailboxState(): Promise<PersistedIpnsMailboxState> {
    if (this.state) return this.state;
    const booted = await bootBrowserRootIdentity({
      routingUrl: this.routingUrl,
      fetchImpl: this.fetchImpl,
    });
    this.state = {
      schema: 'verdant/ipns-mailbox-state/1',
      keypair: booted.mailboxKeypair,
      sequence: booted.mailboxSequence,
      ...(booted.mailboxLastEnvelopeJson ? { lastEnvelopeJson: booted.mailboxLastEnvelopeJson } : {}),
      ...(booted.mailboxLastEnvelopeId ? { lastEnvelopeId: booted.mailboxLastEnvelopeId } : {}),
      ...(booted.mailboxLastEnvelopeDigest
        ? { lastEnvelopeDigest: booted.mailboxLastEnvelopeDigest }
        : {}),
    };
    return this.state;
  }

  private async persistState(): Promise<void> {
    if (!this.state || this.usesInjectedState) return;
    try {
      await updateRootMailboxProgress({
        keypair: this.state.keypair,
        sequence: this.state.sequence,
        lastEnvelopeJson: this.state.lastEnvelopeJson,
        lastEnvelopeId: this.state.lastEnvelopeId,
        lastEnvelopeDigest: this.state.lastEnvelopeDigest,
      });
    } catch (err) {
      if (isNonFatalCustodyStorageError(err)) {
        console.warn('[verdant-mailbox] custody progress mirror write skipped after non-fatal storage error:', err);
        return;
      }
      throw err;
    }
  }

  getLocalIpnsName(): string | null {
    return this.state?.keypair.ipnsName ?? null;
  }

  /**
   * Publishes a signed `verdant/envelope/2` to this host's live public-IPFS IPNS V2 mailbox,
   * automatically archiving the previous head envelope into a V2-only IPNS `prev` locator so
   * offline readers can walk back and recover every missed message, and failing over across
   * eligible independent IPNS writers with bit-identical signed dependency bytes (`NS-2`/`NS-6`).
   */
  publishEnvelope(
    identity: PrismInstanceIdentity,
    params: {
      readonly destinationKeyId: string;
      readonly payload: Readonly<Record<string, unknown>>;
      readonly payloadKind?: EnvelopePayloadKind;
      readonly inReplyTo?: string;
      /** When true, omits `prev` so legacy plaintext chains are unlinked while keeping monotonic sequence. */
      readonly unlinkPrev?: boolean;
      readonly idempotencyKey?: string;
    },
  ): Promise<{
    readonly ipnsName: string;
    readonly seq: number;
    readonly envelope: VerdantEnvelopeV2;
    readonly committedWriterUrl?: string;
    readonly dependencyCount?: number;
  }> {
    const run = this.publishQueue.then(() => this.publishEnvelopeSerialized(identity, params));
    this.publishQueue = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  /** Prepares a signed IPNS head + dependency records ONCE so retries & failovers reuse identical bytes. */
  async prepareEnvelopeBundle(
    identity: PrismInstanceIdentity,
    params: {
      readonly destinationKeyId: string;
      readonly payload: Readonly<Record<string, unknown>>;
      readonly payloadKind?: EnvelopePayloadKind;
      readonly inReplyTo?: string;
      readonly unlinkPrev?: boolean;
      readonly idempotencyKey?: string;
    },
  ): Promise<PreparedIpnsEnvelopeBundle> {
    let st = await this.ensureMailboxState();
    const cp = await this.reservationStore.loadCheckpoint(st.keypair.ipnsName);
    if (cp && cp.sequence > st.sequence) {
      st = {
        ...st,
        sequence: cp.sequence,
        lastEnvelopeJson: cp.envelopeJson,
        lastEnvelopeId: cp.envelopeId,
        lastEnvelopeDigest: cp.digest,
      };
      this.state = st;
    }
    const signedDependencies: SignedIpnsPartArtifact[] = [];
    let prev: IpnsPrevLocator | undefined;

    if (
      !params.unlinkPrev &&
      st.sequence > 0 &&
      st.lastEnvelopeJson &&
      st.lastEnvelopeId &&
      st.lastEnvelopeDigest
    ) {
      const archived = await prepareV2OnlyPartsSigned(te.encode(st.lastEnvelopeJson), 'prev');
      signedDependencies.push(...archived.signedRecords);
      prev = {
        seq: st.sequence,
        id: st.lastEnvelopeId,
        digest: st.lastEnvelopeDigest,
        sha256: archived.sha256,
        parts: archived.parts,
      };
    }

    const nextSeq = st.sequence + 1;
    const sign = (payload: Readonly<Record<string, unknown>>) =>
      createSignedEnvelopeV2(identity, {
        deliveryClass: 'persistent',
        payloadKind: params.payloadKind ?? 'thread-event',
        destinationKeyId: params.destinationKeyId,
        ...(params.inReplyTo ? { inReplyTo: params.inReplyTo } : {}),
        payload: {
          ...payload,
          ipnsMailbox: st.keypair.ipnsName,
          ...(prev ? { prev } : {}),
        },
      });
    let envelope = await sign(params.payload);
    let envJson = JSON.stringify(envelope);
    const { relayPayload, ...rest } = params.payload as { relayPayload?: unknown } & Record<string, unknown>;
    if (
      (te.encode(envJson).byteLength > MAX_INLINE_ENVELOPE_BYTES ||
        keyOrderConflict(envelope) !== null) &&
      relayPayload !== undefined
    ) {
      // Address oversized or locale-ambiguous payloads by sha256 in immutable parts; the head carries only the reference.
      const payloadBytes = te.encode(JSON.stringify(relayPayload));
      const stored = await prepareV2OnlyPartsSigned(payloadBytes, 'part');
      signedDependencies.push(...stored.signedRecords);
      envelope = await sign({
        ...rest,
        relayPayloadRef: { sha256: stored.sha256, bytes: payloadBytes.byteLength, parts: stored.parts },
      });
      envJson = JSON.stringify(envelope);
    }
    const envBytes = te.encode(envJson);
    const valueCid = encodeIdentityCidV1(envBytes);
    const recordBytes = await createSignedIpnsV2Record({
      privateKeyJwk: st.keypair.privateKeyJwk,
      value: `/ipfs/${valueCid}`,
      sequence: nextSeq,
      ttlMs: 60_000,
      validityMs: 48 * 3600_000,
      v2Only: true,
    });
    return {
      idempotencyKey: params.idempotencyKey ?? envelope.digest,
      ipnsName: st.keypair.ipnsName,
      seq: nextSeq,
      envelope,
      envJson,
      recordBytes,
      signedDependencies,
      ...(prev ? { prev } : {}),
    };
  }

  /** Reconciles an ambiguous head outcome against signed mailbox head & reachable prev history (`NS-6`/`NS-9`). */
  async reconcileHead(params: {
    readonly envelopeId: string;
    readonly envelopeDigest: string;
    readonly candidateSeq?: number;
    readonly maxPrevHops?: number;
  }): Promise<{
    readonly status: 'committed' | 'absent' | 'indeterminate';
    readonly headSeq: number;
    readonly headEnvelopeId?: string;
    readonly headEnvelopeDigest?: string;
    readonly headEnvelopeJson?: string;
    readonly matchedAtSeq?: number;
    readonly completeHistoryVerified: boolean;
    readonly reservedRecordSuperseded: boolean;
    readonly hasGatewayCoverageGap: boolean;
    readonly conflictAtHighestSequence: boolean;
  }> {
    const st = await this.ensureMailboxState();
    const gateways: IpnsReadGateway[] =
      this.readGateways && this.readGateways.length > 0
        ? [...this.readGateways]
        : this.getWriteRoutes()
            .filter((r) => r.operations.includes('ipns:read'))
            .map((r) => ({
              url: r.url,
              kind: r.kind === 'trustless-gateway' ? ('trustless-gateway' as const) : ('delegated-routing' as const),
            }));
    if (gateways.length === 0) {
      gateways.push({ url: this.routingUrl, kind: 'delegated-routing' });
    }
    const race = await raceGatewaysForNewestIpnsRecord(st.keypair.ipnsName, gateways, {
      fetchImpl: this.fetchImpl,
    });
    const hasGatewayCoverageGap = race.refusedGateways.some((r) => !/^HTTP 404$/i.test(r.reason.trim()));
    if (!race.winner || !race.winner.record.embeddedBytes || race.conflictAtHighestSequence) {
      const anyNotFound = !race.conflictAtHighestSequence && race.refusedGateways.some((r) => /\bHTTP 404\b/.test(r.reason));
      const allNotFound =
        !race.conflictAtHighestSequence &&
        gateways.length > 0 &&
        race.refusedGateways.length === gateways.length &&
        race.refusedGateways.every((r) => /^HTTP 404$/i.test(r.reason.trim()));
      return {
        status: anyNotFound ? 'absent' : 'indeterminate',
        headSeq: st.sequence,
        completeHistoryVerified: allNotFound,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: race.conflictAtHighestSequence,
      };
    }
    let headEnv: VerdantEnvelopeV2;
    try {
      headEnv = JSON.parse(td.decode(race.winner.record.embeddedBytes)) as VerdantEnvelopeV2;
      const v = await verifyEnvelopeV2(headEnv);
      if (!v.ok) {
        return {
          status: 'indeterminate',
          headSeq: race.winner.sequence,
          completeHistoryVerified: false,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap,
          conflictAtHighestSequence: false,
        };
      }
    } catch {
      return {
        status: 'indeterminate',
        headSeq: race.winner.sequence,
        completeHistoryVerified: false,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: false,
      };
    }
    const headSeq = race.winner.sequence;
    const headEnvJson = JSON.stringify(headEnv);
    if (headEnv.id === params.envelopeId || headEnv.digest === params.envelopeDigest) {
      const changed =
        headSeq > st.sequence ||
        st.lastEnvelopeId !== headEnv.id ||
        st.lastEnvelopeDigest !== headEnv.digest ||
        st.lastEnvelopeJson !== headEnvJson;
      if (changed) {
        this.state = {
          ...st,
          sequence: Math.max(st.sequence, headSeq),
          lastEnvelopeJson: headEnvJson,
          lastEnvelopeId: headEnv.id,
          lastEnvelopeDigest: headEnv.digest,
        };
        await this.persistState();
      }
      return {
        status: 'committed',
        headSeq,
        headEnvelopeId: headEnv.id,
        headEnvelopeDigest: headEnv.digest,
        headEnvelopeJson: headEnvJson,
        matchedAtSeq: headSeq,
        completeHistoryVerified: !hasGatewayCoverageGap,
        reservedRecordSuperseded: false,
        hasGatewayCoverageGap,
        conflictAtHighestSequence: false,
      };
    }

    // Walk verified `prev` links to see if the target committed and was already superseded
    let cursorPrev = (headEnv.payload as { prev?: IpnsPrevLocator } | undefined)?.prev;
    const hops = Math.max(1, params.maxPrevHops ?? 16);
    // The head race already excludes divergent/lower heads. Look for each verified part at
    // gateways that confirmed this exact highest-sequence head, fastest first.
    const routesByUrl = new Map(gateways.map((g) => [g.url.replace(/\/+$/, ''), g]));
    const confirmedRoutes = race.winner.confirmingGateways.flatMap((url) => {
      const route = routesByUrl.get(url);
      return route ? [route] : [];
    });
    let earliestVerifiedSeq = headSeq;
    let reachedPrevExhaustion = !cursorPrev;
    for (let i = 0; i < hops && cursorPrev; i++) {
      const prevBytes = await readVerifiedParts(
        confirmedRoutes,
        cursorPrev,
        this.fetchImpl,
        this.via,
      );
      if (!prevBytes) {
        return {
          status: 'indeterminate',
          headSeq,
          headEnvelopeId: headEnv.id,
          headEnvelopeDigest: headEnv.digest,
          headEnvelopeJson: headEnvJson,
          completeHistoryVerified: false,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap: true,
          conflictAtHighestSequence: false,
        };
      }
      try {
        const prevEnv = JSON.parse(td.decode(prevBytes)) as VerdantEnvelopeV2;
        const pv = await verifyEnvelopeV2(prevEnv);
        if (!pv.ok || prevEnv.id !== cursorPrev.id || prevEnv.digest !== cursorPrev.digest ||
            !Number.isSafeInteger(cursorPrev.seq) || cursorPrev.seq < 0 || cursorPrev.seq !== earliestVerifiedSeq - 1) {
          return {
            status: 'indeterminate',
            headSeq,
            headEnvelopeId: headEnv.id,
            headEnvelopeDigest: headEnv.digest,
            headEnvelopeJson: headEnvJson,
            completeHistoryVerified: false,
            reservedRecordSuperseded: false,
            hasGatewayCoverageGap: true,
            conflictAtHighestSequence: false,
          };
        }
        earliestVerifiedSeq = Math.min(earliestVerifiedSeq, cursorPrev.seq);
        if (prevEnv.id === params.envelopeId || prevEnv.digest === params.envelopeDigest) {
          return {
            status: 'committed',
            headSeq,
            headEnvelopeId: headEnv.id,
            headEnvelopeDigest: headEnv.digest,
            headEnvelopeJson: headEnvJson,
            matchedAtSeq: cursorPrev.seq,
            completeHistoryVerified: !hasGatewayCoverageGap,
            reservedRecordSuperseded: false,
            hasGatewayCoverageGap,
            conflictAtHighestSequence: false,
          };
        }
        cursorPrev = (prevEnv.payload as { prev?: IpnsPrevLocator } | undefined)?.prev;
        if (!cursorPrev) reachedPrevExhaustion = true;
      } catch {
        return {
          status: 'indeterminate',
          headSeq,
          headEnvelopeId: headEnv.id,
          headEnvelopeDigest: headEnv.digest,
          headEnvelopeJson: headEnvJson,
          completeHistoryVerified: false,
          reservedRecordSuperseded: false,
          hasGatewayCoverageGap: true,
          conflictAtHighestSequence: false,
        };
      }
    }

    const completeHistoryVerified =
      !hasGatewayCoverageGap &&
      (reachedPrevExhaustion ||
        (typeof params.candidateSeq === 'number' && earliestVerifiedSeq < params.candidateSeq) ||
        !(headEnv.payload as { prev?: IpnsPrevLocator } | undefined)?.prev);
    const reservedRecordSuperseded =
      completeHistoryVerified &&
      typeof params.candidateSeq === 'number' &&
      headSeq >= params.candidateSeq &&
      (earliestVerifiedSeq < params.candidateSeq || reachedPrevExhaustion);

    if (headSeq > st.sequence) {
      this.state = {
        ...st,
        sequence: headSeq,
        lastEnvelopeJson: headEnvJson,
        lastEnvelopeId: headEnv.id,
        lastEnvelopeDigest: headEnv.digest,
      };
      await this.persistState();
    }
    return {
      status: 'absent',
      headSeq,
      headEnvelopeId: headEnv.id,
      headEnvelopeDigest: headEnv.digest,
      headEnvelopeJson: headEnvJson,
      completeHistoryVerified,
      reservedRecordSuperseded,
      hasGatewayCoverageGap,
      conflictAtHighestSequence: false,
    };
  }

  /** Publishes a prepared IPNS bundle across eligible independent writers (`NS-2`/`NS-5`/`NS-6`). */
  async publishPreparedBundle(
    bundle: PreparedIpnsEnvelopeBundle,
    opts?: { readonly skipPersistState?: boolean },
  ): Promise<{
    readonly ipnsName: string;
    readonly seq: number;
    readonly envelope: VerdantEnvelopeV2;
    readonly committedWriterUrl: string;
    readonly dependencyCount: number;
  }> {
    const st = await this.ensureMailboxState();
    const nowMs = this.nowMsFn();
    const routes = this.getWriteRoutes();
    const selection = selectEligibleIpnsWriters(routes, { nowMs, operation: 'ipns:write' });
    if (selection.eligible.length === 0) {
      const detailMsg = selection.skipped.map((s) => `${s.route.url}: ${s.reason}`).join('; ') || 'no eligible IPNS writers';
      throw new TransportFailureError(
        `refused: no eligible IPNS writer ready (${detailMsg})`,
        {
          stage: 'preflight-or-network',
          operation: 'ipns:write',
          host: routes[0]?.url ?? this._routingUrl,
          status: selection.scopeDenied ? 403 : 429,
          exposedRetryAfterSec:
            selection.skipped[0]?.cooldownRemainingMs > 0
              ? Math.ceil(selection.skipped[0].cooldownRemainingMs / 1000)
              : null,
          opaqueNetworkError: false,
          scopeDenied: selection.scopeDenied,
          indeterminateOutcome: false,
        },
      );
    }

    const attemptsPerWriter = this.putMaxAttempts ?? (selection.eligible.length > 1 ? 1 : undefined);
    let lastError: Error | null = null;
    for (const writer of selection.eligible) {
      try {
        for (const dep of bundle.signedDependencies) {
          await publishIpnsRecordDelegated(writer.url, dep.ipnsName, dep.recordBytes, this.fetchImpl, {
            stage: 'dependency-put',
            throttleScope: writer.throttleScope,
            maxAttempts: attemptsPerWriter,
            nowMs,
            randomFn: this.randomFn,
            sleepImpl: this.sleepImpl,
          });
        }
        await publishIpnsRecordDelegated(writer.url, bundle.ipnsName, bundle.recordBytes, this.fetchImpl, {
          stage: 'head-put',
          throttleScope: writer.throttleScope,
          maxAttempts: attemptsPerWriter,
          nowMs,
          randomFn: this.randomFn,
          sleepImpl: this.sleepImpl,
        });

        this.state = {
          ...st,
          sequence: Math.max(st.sequence, bundle.seq),
          lastEnvelopeJson: bundle.envJson,
          lastEnvelopeId: bundle.envelope.id,
          lastEnvelopeDigest: bundle.envelope.digest,
        };
        if (!opts?.skipPersistState) {
          await this.persistState();
        }
        return {
          ipnsName: bundle.ipnsName,
          seq: bundle.seq,
          envelope: bundle.envelope,
          committedWriterUrl: writer.url,
          dependencyCount: bundle.signedDependencies.length,
        };
      } catch (err) {
        lastError = err instanceof Error ? err : new Error(String(err));
        if (err instanceof TransportFailureError && err.detail.indeterminateOutcome && err.detail.stage === 'head-put') {
          throw err;
        }
        // Try next eligible independent writer using identical signed dependency bytes
      }
    }

    throw lastError ?? new Error('refused: all eligible IPNS writers failed');
  }

  /**
   * Executes linearizable per-signing-mailbox head reservation, fencing, verification, and
   * publication following `verdant/contribution/gateway-send-decision/2` (`NS-9`).
   */
  async publishWithMailboxReservation(
    identity: PrismInstanceIdentity,
    params: {
      readonly destinationKeyId: string;
      readonly payload: Readonly<Record<string, unknown>>;
      readonly payloadKind?: EnvelopePayloadKind;
      readonly inReplyTo?: string;
      readonly unlinkPrev?: boolean;
      readonly idempotencyKey?: string;
      readonly threadId?: string;
      readonly originalAudience?: readonly string[];
      readonly waitIfBusy?: boolean;
      readonly writerId?: string;
    },
  ): Promise<{
    readonly ok: boolean;
    readonly decision: GatewayMailboxDecision;
    readonly ipnsName: string;
    readonly seq?: number;
    readonly envelope?: VerdantEnvelopeV2;
    readonly committedWriterUrl?: string;
    readonly dependencyCount?: number;
    readonly reservedByEventId?: string;
    readonly reservation?: MailboxHeadReservation;
    readonly outcomeUnknown?: boolean;
    readonly error?: string;
    readonly failureDetail?: TransportFailureError['detail'];
  }> {
    const stInitial = await this.ensureMailboxState();
    const mailboxId = stInitial.keypair.ipnsName;
    const store = this.reservationStore;
    const writerId = params.writerId ?? this.writerId;
    const eventId =
      params.idempotencyKey ??
      `evt-${Date.now().toString(36)}-${Math.random().toString(16).slice(2, 10)}`;

    for (let attempt = 0; attempt < 32; attempt++) {
      const acq = await store.acquireReservation({
        mailboxId,
        eventId,
        writerId,
        threadId: params.threadId,
        originalAudience: params.originalAudience,
        destinationKeyId: params.destinationKeyId,
      });

      if (acq.status === 'other-reserved') {
        if (params.waitIfBusy && store.waitForActiveTurn) {
          const waited = await store.waitForActiveTurn(mailboxId);
          if (waited) continue;
        }
        const decision = evaluateGatewayMailboxDecision({ otherEventReserved: true });
        return {
          ok: false,
          decision,
          ipnsName: mailboxId,
          reservedByEventId: acq.reservation.eventId,
          reservation: acq.reservation,
          error: `Waiting for mailbox reservation held by ${acq.reservation.eventId}`,
        };
      }

      let res = acq.reservation;
      let myFenceToken = res.fenceToken;
      const endTurn = store.beginActiveTurn ? store.beginActiveTurn(mailboxId) : () => {};
      try {
        // Handle unknown outcome via authoritative head/history reconciliation BEFORE any PUT or reprepare.
        if (res.outcomeUnknown) {
          const rec = await this.reconcileHead({
            envelopeId: res.envelopeId ?? '',
            envelopeDigest: res.envelopeDigest ?? '',
            candidateSeq: res.nextSequence,
          });
          if (rec.status === 'committed' && rec.headEnvelopeId && rec.headEnvelopeDigest && rec.headEnvelopeJson) {
            const decision = evaluateGatewayMailboxDecision({ verifiedCommittedRecord: true });
            await store.commitCheckpointAndRelease({
              mailboxId,
              reservationId: res.reservationId,
              fenceToken: myFenceToken,
              sequence: rec.headSeq,
              envelopeId: rec.headEnvelopeId,
              digest: rec.headEnvelopeDigest,
              envelopeJson: rec.headEnvelopeJson,
            });
            const headEnv = JSON.parse(rec.headEnvelopeJson) as VerdantEnvelopeV2;
            const curSt = await this.ensureMailboxState();
            this.state = {
              ...curSt,
              sequence: Math.max(curSt.sequence, rec.headSeq),
              lastEnvelopeJson: rec.headEnvelopeJson,
              lastEnvelopeId: rec.headEnvelopeId,
              lastEnvelopeDigest: rec.headEnvelopeDigest,
            };
            await this.persistState();
            return {
              ok: true,
              decision,
              ipnsName: mailboxId,
              seq: res.nextSequence,
              envelope: headEnv,
              dependencyCount: res.signedDependencies?.length ?? 0,
            };
          }

          const verifiedSafeParentForReprepare = Boolean(
            rec.completeHistoryVerified &&
              rec.headSeq >= res.verifiedParentSeq &&
              rec.headEnvelopeId &&
              rec.headEnvelopeDigest &&
              rec.headEnvelopeJson,
          );
          if (rec.reservedRecordSuperseded && verifiedSafeParentForReprepare) {
            res = await store.fenceReservation({
              mailboxId,
              eventId,
              writerId,
              expectedFenceToken: myFenceToken,
            });
            myFenceToken = res.fenceToken;
            evaluateGatewayMailboxDecision({
              verifiedSafeCurrentParent: true,
              priorAttemptFenced: true,
              reservedRecordSuperseded: true,
            });
            await store.saveCheckpoint({
              schema: 'verdant/mailbox-checkpoint/1',
              mailboxId,
              sequence: rec.headSeq,
              fenceToken: myFenceToken,
              envelopeId: rec.headEnvelopeId!,
              digest: rec.headEnvelopeDigest!,
              envelopeJson: rec.headEnvelopeJson!,
              updatedAt: new Date().toISOString(),
            });
            const curSt = await this.ensureMailboxState();
            this.state = {
              ...curSt,
              sequence: rec.headSeq,
              lastEnvelopeJson: rec.headEnvelopeJson!,
              lastEnvelopeId: rec.headEnvelopeId!,
              lastEnvelopeDigest: rec.headEnvelopeDigest!,
            };
            await this.persistState();
            res = await store.runLocked(mailboxId, () =>
              store.saveReservation(
                {
                  ...res,
                  verifiedParentSeq: rec.headSeq,
                  verifiedParentEnvelopeId: rec.headEnvelopeId,
                  verifiedParentEnvelopeDigest: rec.headEnvelopeDigest,
                  verifiedParentEnvelopeJson: rec.headEnvelopeJson,
                  nextSequence: rec.headSeq + 1,
                },
                { expectedFenceToken: myFenceToken },
              ),
            );
          } else {
            const verifiedSafeCurrentParentForRetry = Boolean(
              !rec.conflictAtHighestSequence &&
                ((res.verifiedParentSeq === 0 &&
                  (rec.headSeq === 0 || (rec.status === 'absent' && !rec.headEnvelopeDigest))) ||
                  (rec.headSeq === res.verifiedParentSeq &&
                    (!res.verifiedParentEnvelopeDigest ||
                      rec.headEnvelopeDigest === res.verifiedParentEnvelopeDigest))),
            );
            const sameReservedRecord = Boolean(
              res.candidateRecordBase64 &&
                res.envelopeId &&
                res.envelopeDigest &&
                res.envelopeJson,
            );
            const decision = evaluateGatewayMailboxDecision({
              outcomeUnknown: true,
              verifiedSafeCurrentParent: verifiedSafeCurrentParentForRetry,
              sameReservedRecord,
            });
            if (decision === 'keepReservationAndReconcile') {
              return {
                ok: false,
                decision,
                ipnsName: mailboxId,
                outcomeUnknown: true,
                reservation: res,
                error: 'Mailbox reservation preserved pending authoritative head reconciliation',
              };
            }
          }
        }

        // Prepare candidate bytes deterministically under the reservation if not already persisted.
        if (
          evaluateGatewayMailboxDecision({
            reservationOwned: true,
            preparedBytesPersisted: Boolean(res.candidateRecordBase64 && res.envelopeJson),
          }) === 'prepareReservedRecord'
        ) {
          try {
            // Ensure parent state adopts both durable checkpoint and any higher authoritative live head.
            const liveRec = await this.reconcileHead({
              envelopeId: res.verifiedParentEnvelopeId ?? '',
              envelopeDigest: res.verifiedParentEnvelopeDigest ?? '',
            });
            if (liveRec.headEnvelopeJson && liveRec.headSeq > (this.state?.sequence ?? 0)) {
              await store.saveCheckpoint({
                schema: 'verdant/mailbox-checkpoint/1',
                mailboxId,
                sequence: liveRec.headSeq,
                fenceToken: myFenceToken,
                envelopeId: liveRec.headEnvelopeId!,
                digest: liveRec.headEnvelopeDigest!,
                envelopeJson: liveRec.headEnvelopeJson,
                updatedAt: new Date().toISOString(),
              });
              const curSt = await this.ensureMailboxState();
              this.state = {
                ...curSt,
                sequence: liveRec.headSeq,
                lastEnvelopeJson: liveRec.headEnvelopeJson,
                lastEnvelopeId: liveRec.headEnvelopeId,
                lastEnvelopeDigest: liveRec.headEnvelopeDigest,
              };
            }
            const bundle = await this.prepareEnvelopeBundle(identity, {
              ...params,
              idempotencyKey: eventId,
            });
            const serializedDeps: SerializedSignedDependency[] = bundle.signedDependencies.map((d) => ({
              ipnsName: d.ipnsName,
              recordBase64: encodeBytesBase64(d.recordBytes),
              role: d.role,
              partRef: d.partRef,
            }));
            res = await store.runLocked(mailboxId, () =>
              store.saveReservation(
                {
                  ...res,
                  verifiedParentSeq: bundle.seq - 1,
                  ...(bundle.prev
                    ? {
                        verifiedParentEnvelopeId: bundle.prev.id,
                        verifiedParentEnvelopeDigest: bundle.prev.digest,
                      }
                    : {}),
                  nextSequence: bundle.seq,
                  envelopeId: bundle.envelope.id,
                  envelopeDigest: bundle.envelope.digest,
                  envelopeJson: bundle.envJson,
                  candidateRecordBase64: encodeBytesBase64(bundle.recordBytes),
                  signedDependencies: serializedDeps,
                  ...(bundle.prev ? { prev: bundle.prev } : {}),
                  state: 'prepared',
                  outcomeUnknown: false,
                },
                { expectedFenceToken: myFenceToken },
              ),
            );
          } catch (prepErr) {
            if (res.state === 'reserved' && !res.candidateRecordBase64 && !res.outcomeUnknown) {
              await store.releaseReservation?.(mailboxId, res.reservationId, myFenceToken)?.catch(() => undefined);
            }
            throw prepErr;
          }
        }

        // Reconstruct exact persisted bundle bytes (never re-sign under an existing prepared reservation).
        const envelope = JSON.parse(res.envelopeJson!) as VerdantEnvelopeV2;
        const bundle: PreparedIpnsEnvelopeBundle = {
          idempotencyKey: eventId,
          ipnsName: mailboxId,
          seq: res.nextSequence,
          envelope,
          envJson: res.envelopeJson!,
          recordBytes: decodeBytesBase64(res.candidateRecordBase64!),
          signedDependencies: (res.signedDependencies ?? []).map((d) => ({
            ipnsName: d.ipnsName,
            recordBytes: decodeBytesBase64(d.recordBase64),
            role: d.role,
            partRef: d.partRef,
          })),
          ...(res.prev ? { prev: res.prev } : {}),
        };

        // Verify fence right before PUT.
        await store.runLocked(mailboxId, async () => {
          const latest = await store.loadReservation(mailboxId);
          if (!latest || latest.reservationId !== res.reservationId || latest.fenceToken !== myFenceToken) {
            throw new Error(
              `refused ERR_STALE_FENCE_TOKEN: reservation fence changed before publish (mine=${myFenceToken}, active=${latest?.fenceToken ?? 'none'})`,
            );
          }
          await store.saveReservation(
            { ...latest, state: 'publishing' },
            { expectedFenceToken: myFenceToken },
          );
        });

        try {
          // Persist localStorage checkpoint and clear reservation BEFORE IndexedDB custody
          // persistence so a wedged browser storage process cannot strand a committed PUT in
          // `state: 'publishing'`.
          const pubRes = await this.publishPreparedBundle(bundle, { skipPersistState: true });
          await store.commitCheckpointAndRelease({
            mailboxId,
            reservationId: res.reservationId,
            fenceToken: myFenceToken,
            sequence: bundle.seq,
            envelopeId: bundle.envelope.id,
            digest: bundle.envelope.digest,
            envelopeJson: bundle.envJson,
          });
          const curSt = await this.ensureMailboxState();
          this.state = {
            ...curSt,
            sequence: Math.max(curSt.sequence, bundle.seq),
            lastEnvelopeJson: bundle.envJson,
            lastEnvelopeId: bundle.envelope.id,
            lastEnvelopeDigest: bundle.envelope.digest,
          };
          await this.persistState();
          return {
            ok: true,
            decision: evaluateGatewayMailboxDecision({ verifiedCommittedRecord: true }),
            ipnsName: pubRes.ipnsName,
            seq: pubRes.seq,
            envelope: pubRes.envelope,
            committedWriterUrl: pubRes.committedWriterUrl,
            dependencyCount: pubRes.dependencyCount,
          };
        } catch (err) {
          const detail = err instanceof TransportFailureError ? err.detail : undefined;
          const isUnknown = Boolean(detail?.indeterminateOutcome && detail?.stage === 'head-put');
          await store.runLocked(mailboxId, async () => {
            const latest = await store.loadReservation(mailboxId);
            if (!latest || latest.reservationId !== res.reservationId || latest.fenceToken !== myFenceToken) {
              throw new Error(
                `refused ERR_STALE_FENCE_TOKEN: reservation fenced during publish error`,
              );
            }
            await store.saveReservation(
              {
                ...latest,
                state: isUnknown ? 'unknown' : 'prepared',
                outcomeUnknown: isUnknown,
              },
              { expectedFenceToken: myFenceToken },
            );
          });
          return {
            ok: false,
            decision: isUnknown
              ? evaluateGatewayMailboxDecision({ outcomeUnknown: true })
              : evaluateGatewayMailboxDecision({ reservationOwned: true, preparedBytesPersisted: true }),
            ipnsName: mailboxId,
            outcomeUnknown: isUnknown,
            reservation: (await store.loadReservation(mailboxId)) ?? res,
            error: err instanceof Error ? err.message : 'IPNS publish failed',
            failureDetail: detail,
          };
        }
      } finally {
        endTurn();
      }
    }

    const finalDecision = evaluateGatewayMailboxDecision({ otherEventReserved: true });
    return {
      ok: false,
      decision: finalDecision,
      ipnsName: mailboxId,
      error: 'Mailbox reservation contention limit reached',
    };
  }

  private async publishEnvelopeSerialized(
    identity: PrismInstanceIdentity,
    params: {
      readonly destinationKeyId: string;
      readonly payload: Readonly<Record<string, unknown>>;
      readonly payloadKind?: EnvelopePayloadKind;
      readonly inReplyTo?: string;
      readonly unlinkPrev?: boolean;
      readonly idempotencyKey?: string;
    },
  ): Promise<{
    readonly ipnsName: string;
    readonly seq: number;
    readonly envelope: VerdantEnvelopeV2;
    readonly committedWriterUrl: string;
    readonly dependencyCount: number;
  }> {
    const res = await this.publishWithMailboxReservation(identity, {
      ...params,
      waitIfBusy: true,
    });
    if (res.ok && res.envelope && res.seq !== undefined) {
      return {
        ipnsName: res.ipnsName,
        seq: res.seq,
        envelope: res.envelope,
        committedWriterUrl: res.committedWriterUrl ?? this._routingUrl,
        dependencyCount: res.dependencyCount ?? 0,
      };
    }
    if (res.failureDetail) {
      throw new TransportFailureError(res.error ?? 'IPNS publish failed', res.failureDetail);
    }
    throw new Error(res.error ?? 'IPNS publish failed');
  }

  /**
   * Polls a peer's public-IPFS `k51…` IPNS V2 mailbox, walks `prev` locators back to any
   * previously seen digest (offline catch-up!), cryptographically verifies every Ed25519
   * IPNS V2 record AND inner P-256/BLAKE3 `verdant/envelope/2`, and returns new verified
   * envelopes in chronological order (oldest -> newest).
   */
  async pollPeerMailbox(
    peerIpnsName: string,
    opts?: {
      readonly maxPrevDepth?: number;
      /** Inspect just the verified live head without consuming the history walk's cursor or digest. */
      readonly headOnly?: boolean;
      /** Durably account for a signed incoming wrapper before moving any history cursor past it. */
      readonly beforeMarkVerified?: (envelope: VerdantEnvelopeV2) => Promise<void>;
      readonly onVerifiedEnvelope?: (envelope: VerdantEnvelopeV2) => Promise<void>;
    },
  ): Promise<IpnsMailboxPollResult> {
    const seenDigests = this.seenDigestsByPeer.get(peerIpnsName) ?? new Set<string>();
    this.seenDigestsByPeer.set(peerIpnsName, seenDigests);
    const refused: string[] = [];

    let headDec: VerifiedIpnsV2Record | null = null;
    let headEmbeddedBytes: Uint8Array | null = null;
    let headWinnerGatewayUrl: string | null = null;

    const durable = Boolean(opts?.beforeMarkVerified);
    if (this.readGateways?.length || durable) {
      const durableHead = durable ? await readVerifiedMailboxHead(peerIpnsName) : null;
      const cachedBytes = durableHead ?? this.cachedHeadBytesByPeer.get(peerIpnsName);
      const routes = this.readGateways?.length ? this.readGateways : [{ url: this.routingUrl }];
      const race = await raceGatewaysForNewestIpnsRecord(peerIpnsName, routes, {
        fetchImpl: this.fetchImpl,
        ...(cachedBytes ? { cached: { recordBytes: cachedBytes } } : {}),
      });
      for (const r of race.refusedGateways) {
        refused.push(`${r.url}: ${r.reason}`);
      }
      if (race.conflictAtHighestSequence) {
        if (durable) {
          for (const record of race.conflictingRecords ?? []) await commitVerifiedMailboxHead(peerIpnsName, record);
        }
        refused.push(`conflict at highest sequence (${race.conflictingValues.length} distinct values)`);
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused,
        };
      }
      if (!race.winner || !race.winner.record.embeddedBytes) {
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused: refused.length > 0 ? refused : ['no valid IPNS V2 record across gateways'],
        };
      }
      const retained = durable
        ? await commitVerifiedMailboxHead(peerIpnsName, race.winner.rawBytes)
        : { bytes: race.winner.rawBytes, conflict: false };
      if (!retained.bytes || retained.conflict) {
        refused.push(retained.conflict ? 'conflict at highest retained sequence' : 'no unexpired retained head');
        return { ipnsName: peerIpnsName, headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0, envelopes: [], recoveredFromPrev: 0, refused };
      }
      // A concurrently receiving tab may already have committed a newer, independently verified head.
      headDec = retained.bytes === race.winner.rawBytes
        ? race.winner.record : await verifyAndDecodeIpnsV2Record(peerIpnsName, retained.bytes);
      if (!headDec.ok || !headDec.embeddedBytes) {
        throw new Error('Refused unverified durable mailbox head.');
      }
      this.cachedHeadBytesByPeer.set(peerIpnsName, retained.bytes);
      headEmbeddedBytes = headDec.embeddedBytes;
      headWinnerGatewayUrl = race.winner.source === 'gateway' ? race.winner.gatewayUrl : null;
    } else {
      const cooldownMs = getGatewayCooldownRemainingMs(this.routingUrl);
      if (cooldownMs > 0) {
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused: [`HTTP 429 cooldown (${Math.ceil(cooldownMs / 1000)}s remaining)`],
        };
      }
      const headUrl = ipnsHeadReadUrl(this.routingUrl, peerIpnsName, this.via);
      // IMPORTANT: Do NOT send a `Cache-Control` request header! `delegated-ipfs.dev` rejects
      // `cache-control` in CORS preflight (204 without Access-Control-Allow-Origin), blocking
      // browser GETs. `Accept` alone is CORS-safelisted (zero preflight) and `cache: 'no-store'`
      // bypasses local browser HTTP cache without triggering CORS preflight.
      let res = await this.fetchImpl(headUrl, {
        headers: { Accept: 'application/vnd.ipfs.ipns-record' },
        cache: 'no-store',
      });
      if (res.status === 429) {
        markGatewayRateLimited(this.routingUrl, res.headers?.get?.('Retry-After') ?? null);
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused: [`HTTP 429`],
        };
      }
      if (res.ok) {
        clearGatewayCooldown(this.routingUrl);
        const ageSec = Number(res.headers?.get?.('age') ?? '0');
        const cc = res.headers?.get?.('cache-control') ?? '';
        const maxAgeMatch = /max-age=(\d+)/i.exec(cc);
        const maxAgeSec = maxAgeMatch ? Number(maxAgeMatch[1]) : 60;
        if (Number.isFinite(ageSec) && ageSec >= maxAgeSec && !isGatewayRateLimited(this.routingUrl)) {
          await new Promise((resolve) => setTimeout(resolve, 900));
          const refreshed = await this.fetchImpl(headUrl, {
            headers: { Accept: 'application/vnd.ipfs.ipns-record' },
            cache: 'no-store',
          });
          if (refreshed.status === 429) {
            markGatewayRateLimited(this.routingUrl, refreshed.headers?.get?.('Retry-After') ?? null);
          } else if (refreshed.ok) {
            res = refreshed;
          }
        }
      }
      if (!res.ok) {
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused: [`HTTP ${res.status}`],
        };
      }

      const rawBytes = new Uint8Array(await res.arrayBuffer());
      const decoded = await verifyAndDecodeIpnsV2Record(peerIpnsName, rawBytes);
      if (!decoded.ok || !decoded.embeddedBytes) {
        return {
          ipnsName: peerIpnsName,
          headSeq: this.lastSeqByPeer.get(peerIpnsName) ?? 0,
          envelopes: [],
          recoveredFromPrev: 0,
          refused: [`IPNS V2 refused: ${decoded.reason}`],
        };
      }
      this.cachedHeadBytesByPeer.set(peerIpnsName, rawBytes);
      headDec = decoded;
      headEmbeddedBytes = decoded.embeddedBytes;
    }

    const headSeq = headDec.sequence ?? 0;
    const prevSeq = this.lastSeqByPeer.get(peerIpnsName) ?? 0;
    if (headSeq > 0 && headSeq <= prevSeq) {
      return { ipnsName: peerIpnsName, headSeq: prevSeq, envelopes: [], recoveredFromPrev: 0, refused };
    }

    const collected: VerdantEnvelopeV2[] = [];
    let recoveredFromPrev = 0;
    // The head sequence is only recorded as seen once the head and its whole `prev` chain were read without a
    // refusal; otherwise the next poll walks again (already-held digests stop the walk) instead of skipping the gap.
    let walkComplete = true;
    const refusedBefore = refused.length;

    const ingestRaw = async (rawBytes: Uint8Array, expectedDigest?: string): Promise<VerdantEnvelopeV2 | null> => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(td.decode(rawBytes));
      } catch {
        refused.push('malformed envelope JSON');
        return null;
      }
      const v = await verifyEnvelopeV2(parsed, { seenNonces: new Set() });
      if (!v.ok) {
        refused.push(`${v.code}: ${v.reason}`);
        return null;
      }
      if (expectedDigest && v.envelope.digest !== expectedDigest) {
        refused.push(`prev digest mismatch (${v.envelope.digest} != ${expectedDigest})`);
        return null;
      }
      if (seenDigests.has(v.envelope.digest)) {
        return null;
      }
      await opts?.beforeMarkVerified?.(v.envelope);
      if (!opts?.headOnly) seenDigests.add(v.envelope.digest);
      return v.envelope;
    };

    const headEnv = await ingestRaw(headEmbeddedBytes);
    if (headEnv && opts?.onVerifiedEnvelope) {
      // A failed optional display attempt must never interrupt archival verification or advance its cursor.
      await opts.onVerifiedEnvelope(headEnv).catch(() => {});
    }
    if (opts?.headOnly) {
      return { ipnsName: peerIpnsName, headSeq, envelopes: [], recoveredFromPrev: 0, refused };
    }
    // Unbounded `prev` hash-chain walk via Studio's `walkChunk` (chunks of CHUNK=16, no 16-item cap!)
    const maxDepth =
      typeof opts?.maxPrevDepth === 'number' && Number.isFinite(opts.maxPrevDepth)
        ? Math.max(0, Math.floor(opts.maxPrevDepth))
        : Number.POSITIVE_INFINITY;
    const partGatewayOrder = Array.from(
      new Set([
        ...(headWinnerGatewayUrl ? [headWinnerGatewayUrl.replace(/\/+$/, '')] : []),
        ...(this.readGateways ?? []).map((g) => g.url.replace(/\/+$/, '')),
        this.routingUrl.replace(/\/+$/, ''),
      ]),
    ).filter(Boolean);
    const fetchPart = async (part: IpnsPartRef): Promise<Uint8Array | null> => {
      for (const baseUrl of partGatewayOrder) {
        const bytes = await fetchPartRecord(baseUrl, part.ipns, this.fetchImpl, this.via);
        if (bytes) return bytes;
      }
      return null;
    };
    let remaining = maxDepth;
    /** Walks `prev` from `start` until a held digest, the chain's end, or a refusal (returns the refused locator). */
    const walkFrom = async (start: IpnsPrevLocator): Promise<IpnsPrevLocator | null> => {
      let cursor: IpnsPrevLocator | null | undefined = start;
      const walkStore = {
        has: async (digest: string) => seenDigests.has(digest),
        cursor: async () => cursor,
        commit: async (
          _id: string,
          events: Array<{ digest: string; envelope: VerdantEnvelopeV2 }>,
          nextAt: IpnsPrevLocator | null,
        ) => {
          for (const item of events) {
            if (!seenDigests.has(item.digest)) {
              try {
                await opts?.beforeMarkVerified?.(item.envelope);
              } catch (error) {
                // With durable staging, each walker step is one locator. Keep this precise failure for retry.
                if (cursor) this.resumePrevByPeer.set(peerIpnsName, cursor);
                throw error;
              }
              seenDigests.add(item.digest);
              collected.push(item.envelope);
              recoveredFromPrev += 1;
              if (opts?.onVerifiedEnvelope) await opts.onVerifiedEnvelope(item.envelope).catch(() => {});
            }
          }
          cursor = nextAt;
        },
      };
      while (cursor && remaining > 0) {
        // Surface a verified predecessor before fetching the next, possibly unavailable, link.
        const stepChunk = Math.min(opts?.onVerifiedEnvelope || opts?.beforeMarkVerified ? 1 : CHUNK, remaining);
        const res = (await walkChunk({
          mailbox: { id: peerIpnsName, resolveHead: async () => cursor },
          store: walkStore,
          fetchPart,
          verifyEnvelope: studioVerifyEnvelope,
          chunk: stepChunk,
        })) as { state: 'continue' | 'stop' | 'refused'; code?: string; why?: string; kept: number };
        if (Number.isFinite(remaining)) remaining -= res.kept;
        if (res.state === 'refused') {
          refused.push(`prev recovery refused (${res.code ?? 'ERR_PREV_MISMATCH'}): ${res.why ?? 'verification failed'}`);
          walkComplete = false;
          return cursor ?? null;
        }
        if (res.state === 'stop') break;
      }
      // A bounded walk pauses at its next locator. Reaching the read budget is not chain exhaustion.
      if (cursor && remaining === 0) {
        walkComplete = false;
        return cursor;
      }
      return null;
    };

    if (headEnv) {
      collected.push(headEnv);
      const startPrev = (headEnv.payload as { prev?: IpnsPrevLocator })?.prev;
      if (startPrev && startPrev.parts?.length) {
        const failedAt = await walkFrom(startPrev);
        if (failedAt) this.resumePrevByPeer.set(peerIpnsName, failedAt);
      }
    }
    // Resume a walk an earlier poll could not finish (a part was unreadable), so a gap behind an already-held
    // newer event is still filled instead of being skipped for the life of the tab.
    const resume = this.resumePrevByPeer.get(peerIpnsName);
    if (resume && walkComplete && maxDepth > 0) {
      const failedAgain = await walkFrom(resume);
      if (failedAgain) this.resumePrevByPeer.set(peerIpnsName, failedAgain);
      else this.resumePrevByPeer.delete(peerIpnsName);
    }

    if (refused.length > refusedBefore) walkComplete = false;
    if (headSeq > prevSeq && walkComplete) {
      this.lastSeqByPeer.set(peerIpnsName, Math.max(headSeq, this.lastSeqByPeer.get(peerIpnsName) ?? 0));
    }

    // Deliver oldest -> newest
    collected.reverse();
    return {
      ipnsName: peerIpnsName,
      headSeq: Math.max(headSeq, prevSeq),
      envelopes: collected,
      recoveredFromPrev,
      refused,
    };
  }
}
