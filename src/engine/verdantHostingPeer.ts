/**
 * Always-On VerdantUI Browser Hosting Peer (`src/engine/verdantHostingPeer.ts`)
 *
 * Turns every open VerdantUI browser tab into an active `VE-82..86` Verdant hosting peer:
 *   1. Holds verified `STCH2_RS` shards in OPFS (`verdant-kernel-v1/<capsuleKappa>/`)
 *      bounded dynamically by origin storage quota (`navigator.storage.estimate()`),
 *      matching `afflom/verdant-engine/site/kernel/kernel-page.mjs`.
 *   2. Subscribes dynamically to `verdant/catalog-pin/1` documents (such as
 *      `stitch://verdant/studio-catalog`) announced via live `frame-update` events on the
 *      Stitch Identity Stream, cleanly replacing stale catalog kappas with no hardcoded seeds.
 *   3. Exposes `window.verdantKernel` with exact `afflom/verdant-engine/site/kernel/kernel-page.mjs`
 *      parity (`invite`, `accept`, `subscribe`, `subscribeCapsule`, `inventory`, `catalogs`,
 *      `wants`, `subscribedKappas`, `rebuildCapsule`).
 *   4. Bridges WebRTC `verdant-kernel-v1` JSEP offers/answers automatically over Stitch
 *      (`verdant/kernel-signal/1`) as well as manual invite/accept pairing in Settings.
 */

import {
  KERNEL_CHANNEL_LABEL,
  attachKernelChannel,
  createKernelCustody,
  type CatalogPin,
  type KernelCustody,
  type KernelInventoryEntry,
} from './stitchKernelCustody';
import { getVerdantStitchSyncClient } from './verdantStitchSync';

const CATALOGS_STORAGE_KEY = 'verdant_hosted_catalogs_v2';
const LEGACY_SUBSCRIPTIONS_KEY = 'verdant_hosted_catalog_subscriptions_v1';
const HEX64_GLOBAL_RE = /\b[0-9a-f]{64}\b/gi;

export interface VerdantHostingSnapshot {
  readonly restored: boolean;
  readonly inventory: readonly KernelInventoryEntry[];
  readonly catalogs: readonly CatalogPin[];
  readonly subscribedKappas: readonly string[];
  readonly peerConnected: boolean;
  readonly quotaBytes: number | null;
  readonly lastEvent: string | null;
}

export interface VerdantKernelWindowApi {
  invite(): Promise<RTCSessionDescriptionInit>;
  accept(desc: RTCSessionDescriptionInit): Promise<RTCSessionDescriptionInit | null>;
  subscribe(catalogPinText: string | CatalogPin): CatalogPin;
  subscribeCapsule(capsuleKappa: string): void;
  inventory(): readonly KernelInventoryEntry[];
  catalogs(): readonly CatalogPin[];
  wants(capsuleKappa: string): boolean;
  subscribedKappas(): readonly string[];
  rebuildCapsule(capsuleKappa: string): Promise<Uint8Array>;
}

declare global {
  interface Window {
    verdantKernel?: VerdantKernelWindowApi;
  }
}

interface PersistedSubscriptionsV2 {
  readonly catalogs?: readonly CatalogPin[];
  readonly explicitKappas?: readonly string[];
}

export class VerdantHostingPeer {
  readonly custody: KernelCustody;
  private listeners = new Set<() => void>();
  private pc: RTCPeerConnection | null = null;
  private stitchUnsub: (() => void) | null = null;
  private kernelSignalUnsub: (() => void) | null = null;
  private restored = false;
  private peerConnected = false;
  private quotaBytes: number | null = null;
  private lastEvent: string | null = null;
  private seenFrameIds = new Set<string>();
  private explicitKappas = new Set<string>();
  private snapshot: VerdantHostingSnapshot;

  constructor() {
    this.custody = createKernelCustody({
      onEvent: ({ kind, detail }) => {
        if (kind === 'shard-stored' || kind === 'pin-added' || kind === 'catalog-subscribed') {
          this.lastEvent = `${kind}: ${String(detail.name ?? detail.capsuleKappa ?? '')}`;
          this.recompute();
        }
      },
    });

    this.loadSavedSubscriptions();
    this.snapshot = this.buildSnapshot();

    if (typeof window !== 'undefined') {
      void this.bootBrowserPeer();
    }
  }

  private loadSavedSubscriptions(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      const rawV2 = localStorage.getItem(CATALOGS_STORAGE_KEY);
      if (rawV2) {
        const saved = JSON.parse(rawV2) as PersistedSubscriptionsV2;
        if (Array.isArray(saved.catalogs)) {
          for (const cat of saved.catalogs) {
            try {
              this.custody.subscribe(cat);
            } catch {
              // Skip invalid saved catalog
            }
          }
        }
        if (Array.isArray(saved.explicitKappas)) {
          for (const k of saved.explicitKappas) {
            if (typeof k === 'string' && /^[0-9a-f]{64}$/i.test(k)) {
              const lower = k.toLowerCase();
              this.explicitKappas.add(lower);
              this.custody.subscribeCapsule(lower);
            }
          }
        }
        return;
      }
      // One-time cleanup of legacy v1 flat kappa cache (which may hold stale pre-catalog seeds)
      if (localStorage.getItem(LEGACY_SUBSCRIPTIONS_KEY)) {
        localStorage.removeItem(LEGACY_SUBSCRIPTIONS_KEY);
      }
    } catch {
      // Ignore corrupt storage
    }
  }

  private saveSubscriptions(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      const payload: PersistedSubscriptionsV2 = {
        catalogs: this.custody.subscribedCatalogs(),
        explicitKappas: Array.from(this.explicitKappas),
      };
      localStorage.setItem(CATALOGS_STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota
    }
  }

  private buildSnapshot(): VerdantHostingSnapshot {
    return {
      restored: this.restored,
      inventory: this.custody.inventory(),
      catalogs: this.custody.subscribedCatalogs(),
      subscribedKappas: this.custody.subscribedKappas(),
      peerConnected: this.peerConnected,
      quotaBytes: this.quotaBytes,
      lastEvent: this.lastEvent,
    };
  }

  private recompute(): void {
    this.snapshot = this.buildSnapshot();
    for (const l of this.listeners) {
      try {
        l();
      } catch {
        // Ignore listener error
      }
    }
  }

  subscribeListener = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getSnapshot = (): VerdantHostingSnapshot => this.snapshot;

  subscribeCatalog(catalogPinInput: string | CatalogPin): CatalogPin {
    const parsed = this.custody.subscribe(catalogPinInput);
    // Drop any explicit kappas now superseded by this catalog's previous or current pin
    const active = new Set(this.custody.subscribedKappas());
    for (const k of Array.from(this.explicitKappas)) {
      if (!active.has(k)) this.explicitKappas.delete(k);
    }
    this.saveSubscriptions();
    this.lastEvent = `Subscribed to ${parsed.name} (${parsed.entries.length + 1} capsules)`;
    this.recompute();
    return parsed;
  }

  subscribeCapsule(capsuleKappa: string): void {
    const lower = capsuleKappa.trim().toLowerCase();
    this.custody.subscribeCapsule(lower);
    this.explicitKappas.add(lower);
    this.saveSubscriptions();
    this.recompute();
  }

  private gatherLocalDescription(pc: RTCPeerConnection): Promise<RTCSessionDescriptionInit> {
    return new Promise((resolveDesc) => {
      const done = () => resolveDesc(pc.localDescription!.toJSON());
      const timer = setTimeout(done, 2000);
      pc.onicegatheringstatechange = () => {
        if (pc.iceGatheringState === 'complete') {
          clearTimeout(timer);
          done();
        }
      };
    });
  }

  private bindChannel(channel: RTCDataChannel): void {
    const peer = attachKernelChannel(channel, this.custody, {
      onEvent: ({ kind, detail }) => {
        if (kind === 'peer-inventory') {
          void peer
            .fillFromPeer()
            .then((got) => {
              this.lastEvent =
                got.length > 0
                  ? `Held ${got.length} verified shard(s) from connected peer.`
                  : 'Peer inventory synced.';
              this.recompute();
            })
            .catch((err) => {
              this.lastEvent = `Peer sync refused: ${err instanceof Error ? err.message : String(err)}`;
              this.recompute();
            });
        } else if (kind === 'shard-served') {
          this.lastEvent = `Served shard #${String(detail.index ?? '')} of ${String(detail.capsuleKappa ?? '').slice(0, 12)}…`;
          this.recompute();
        }
      },
    });
    const greet = () => {
      this.peerConnected = true;
      peer.announce();
      this.recompute();
    };
    channel.onclose = () => {
      this.peerConnected = false;
      this.recompute();
    };
    if (channel.readyState === 'open') greet();
    else channel.onopen = greet;
  }

  async invite(): Promise<RTCSessionDescriptionInit> {
    if (typeof RTCPeerConnection === 'undefined') {
      throw new Error('refused: RTCPeerConnection unavailable');
    }
    this.pc?.close();
    const pc = new RTCPeerConnection();
    this.pc = pc;
    this.bindChannel(pc.createDataChannel(KERNEL_CHANNEL_LABEL));
    await pc.setLocalDescription(await pc.createOffer());
    return this.gatherLocalDescription(pc);
  }

  async accept(desc: RTCSessionDescriptionInit): Promise<RTCSessionDescriptionInit | null> {
    if (typeof RTCPeerConnection === 'undefined') {
      throw new Error('refused: RTCPeerConnection unavailable');
    }
    if (desc.type !== 'offer') {
      if (!this.pc) throw new Error('refused: no pending invite for answer');
      await this.pc.setRemoteDescription(desc);
      return null;
    }
    this.pc?.close();
    const pc = new RTCPeerConnection();
    this.pc = pc;
    pc.ondatachannel = ({ channel }) => {
      if (channel.label === KERNEL_CHANNEL_LABEL) {
        this.bindChannel(channel);
      }
    };
    await pc.setRemoteDescription(desc);
    await pc.setLocalDescription(await pc.createAnswer());
    return this.gatherLocalDescription(pc);
  }

  private ingestStitchUpdates(): void {
    const snap = getVerdantStitchSyncClient().getSnapshot();
    let changed = false;
    for (const events of Object.values(snap.eventsByThread)) {
      for (const ev of events) {
        if (ev.kind !== 'frame-update' || this.seenFrameIds.has(ev.id)) continue;
        this.seenFrameIds.add(ev.id);

        // 1. Authoritative VE-86 catalogPin replaces any previous pin for the same catalog name
        if (ev.data?.catalogPin && typeof ev.data.catalogPin === 'object') {
          try {
            this.custody.subscribe(ev.data.catalogPin as CatalogPin);
            changed = true;
            continue;
          } catch {
            // Fall through to single-kappa extraction if not a valid CatalogPin
          }
        }
        // 2. Single-capsule frame-update fallback (only when no full CatalogPin is attached)
        if (typeof ev.data?.kernelKappa === 'string' && /^[0-9a-f]{64}$/i.test(ev.data.kernelKappa)) {
          const lower = ev.data.kernelKappa.toLowerCase();
          if (!this.custody.wants(lower)) {
            this.custody.subscribeCapsule(lower);
            this.explicitKappas.add(lower);
            changed = true;
          }
        } else {
          const matches = ev.body.match(HEX64_GLOBAL_RE) ?? [];
          for (const kappa of matches) {
            const lower = kappa.toLowerCase();
            if (!this.custody.wants(lower)) {
              this.custody.subscribeCapsule(lower);
              this.explicitKappas.add(lower);
              changed = true;
            }
          }
        }
      }
    }
    if (changed) {
      this.saveSubscriptions();
      this.recompute();
    }
  }

  private async bootBrowserPeer(): Promise<void> {
    const withStorageTimeout = <T,>(promise: Promise<T> | undefined, timeoutMs = 2_000): Promise<T | undefined> => {
      if (!promise) return Promise.resolve(undefined);
      let timer: ReturnType<typeof setTimeout> | null = null;
      const timeout = new Promise<undefined>((resolve) => {
        timer = setTimeout(() => {
          timer = null;
          resolve(undefined);
        }, timeoutMs);
      });
      return Promise.race([
        promise.finally(() => {
          if (timer !== null) {
            clearTimeout(timer);
            timer = null;
          }
        }),
        timeout,
      ]);
    };

    try {
      await withStorageTimeout(navigator.storage?.persist?.());
    } catch {
      // Optional
    }
    // Bound custody dynamically by the origin's storage quota (matching kernel-page.mjs)
    // so multi-hundred-MB capsules like Studio (~962 MB, 21 shards) are admitted cleanly.
    try {
      const est = await withStorageTimeout(navigator.storage?.estimate?.());
      if (est?.quota && est.quota > 0) {
        this.quotaBytes = est.quota;
        this.custody.budget.setLimits({
          storageBytes: est.quota,
          transferBytes: est.quota,
          requests: Math.max(65_536, this.custody.budget.limits.requests),
        });
      }
    } catch {
      // Keep safe defaults when storage.estimate() is unavailable
    }

    try {
      await this.custody.restore();
    } catch {
      // Non-fatal OPFS fallback
    }
    this.restored = true;

    // Expose exact `verdant-engine/site/kernel/kernel-page.mjs` window API so hosting peers can connect directly
    window.verdantKernel = {
      invite: () => this.invite(),
      accept: (desc) => this.accept(desc),
      subscribe: (text) => this.subscribeCatalog(text),
      subscribeCapsule: (kappa) => this.subscribeCapsule(kappa),
      inventory: () => this.custody.inventory(),
      catalogs: () => this.custody.subscribedCatalogs(),
      wants: (kappa) => this.custody.wants(kappa),
      subscribedKappas: () => this.custody.subscribedKappas(),
      rebuildCapsule: (kappa) => this.custody.rebuildCapsule(kappa),
    };

    // Reactively subscribe to live Stitch `frame-update` re-pins & JSEP WebRTC kernel signals
    const stitch = getVerdantStitchSyncClient();
    this.stitchUnsub = stitch.subscribe(() => {
      this.ingestStitchUpdates();
    });
    this.kernelSignalUnsub = stitch.onKernelSignal((signal) => {
      void this.handleStitchKernelSignal(signal);
    });
    this.ingestStitchUpdates();
    this.recompute();
  }

  private async handleStitchKernelSignal(signal: {
    readonly from: string;
    readonly to?: string;
    readonly description: RTCSessionDescriptionInit;
  }): Promise<void> {
    const stitch = getVerdantStitchSyncClient();
    const myId = stitch.getSnapshot().localPrismId;
    if (!myId || signal.from === myId) return;
    if (signal.to && signal.to !== myId) return;
    try {
      const reply = await this.accept(signal.description);
      if (reply) {
        await stitch.sendKernelSignal({ to: signal.from, description: reply });
      }
    } catch (err) {
      this.lastEvent = `Signal error: ${err instanceof Error ? err.message : String(err)}`;
      this.recompute();
    }
  }

  dispose(): void {
    this.stitchUnsub?.();
    this.stitchUnsub = null;
    this.kernelSignalUnsub?.();
    this.kernelSignalUnsub = null;
    this.pc?.close();
    this.pc = null;
    this.peerConnected = false;
    this.listeners.clear();
  }
}

let hostingPeerSingleton: VerdantHostingPeer | null = null;

export function getVerdantHostingPeer(): VerdantHostingPeer {
  if (!hostingPeerSingleton) {
    hostingPeerSingleton = new VerdantHostingPeer();
  }
  return hostingPeerSingleton;
}

export function disposeVerdantHostingPeer(): void {
  if (!hostingPeerSingleton) return;
  hostingPeerSingleton.dispose();
  hostingPeerSingleton = null;
}
